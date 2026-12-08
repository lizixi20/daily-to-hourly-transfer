"""Neural corrections for hourly runoff, conditioned on a frozen daily teacher."""

import torch
from torch import nn
from torch.nn import functional as F

EDGES = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    10,
    12,
    15,
    18,
    21,
    24,
    30,
    36,
    42,
    48,
    60,
    72,
    84,
    96,
    120,
    144,
    168,
    192,
    216,
    241,
]
LAGS = (0, 1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48, 72, 96, 120, 168)


class Hybrid(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.kind = c["kind"]
        self.use_wx = c["weather"]
        self.use_h = c["hidden"]
        n = c["width"]
        self.daily = nn.Sequential(
            nn.Linear(1024, n // 2), nn.LayerNorm(n // 2), nn.SiLU()
        )
        self.hour = (
            nn.Sequential(nn.Linear(256, n // 2), nn.LayerNorm(n // 2), nn.SiLU())
            if self.use_h
            else None
        )
        nin = (
            n // 2 * (1 + int(self.use_h))
            + 25
            + 3
            + (3 * (len(EDGES) - 1) if self.use_wx else 0)
        )
        self.trunk = nn.Sequential(
            nn.Linear(nin, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
        )
        self.out = nn.Linear(n, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, t, h, w, s, b, d, mask):
        features = [
            self.daily(t),
            s,
            b.log1p()[:, None],
            d.log1p()[:, None],
            (d - b).asinh()[:, None],
        ]
        if self.use_h:
            features.append(self.hour(h))
        if self.use_wx:
            features.append(w)
        p, a = self.out(self.trunk(torch.cat(features, 1))).unbind(1)
        if self.kind == "ratio":
            # Multiplicative correction for high flows; signed additive correction for small flows.
            pred = (
                (b + 0.1) * torch.exp(2.5 * torch.tanh(p / 2.5))
                - 0.1
                + (1 + d.sqrt()) * a
            )
        elif self.kind == "prior":
            # Predict runoff depth from the teacher's last full day and hour-scale catchment response.
            pred = (
                (d + 0.2) * torch.exp(3 * torch.tanh(p / 3)) - 0.2 + (1 + d.sqrt()) * a
            )
        else:
            # Learnable mixture of a corrected baseline and a corrected daily prior.
            pred = torch.lerp(
                b,
                (d + 0.25) * torch.exp(3 * torch.tanh(p / 3)) - 0.25,
                torch.sigmoid(a),
            )
        return torch.where(mask, pred, b)


def loss_value(pred, b, c):
    y = b[7] / b[8]
    sd = (b[10] / b[8]).clamp_min(0.02)
    denominator = sd + 0.15 if c["loss"] != "flow" else sd + 2.7642 / b[8]
    e = (pred - y) / denominator
    keep = ((b[9] + 1) * 2654435761 % 4294967296 % 5) != c.get("omit_basin_fold", -1)
    if c["loss"] == "robust":
        return F.smooth_l1_loss(e[keep], torch.zeros_like(e[keep]), beta=1.5)
    if c["loss"] == "mixed":
        compressed = (pred.clamp_min(0) + 0.05).sqrt() - (y + 0.05).sqrt()
        return (
            e[keep].square().clamp_max(1e6).mean()
            + 0.10 * (compressed[keep].square() / denominator[keep]).mean()
        )
    if c["loss"] == "peak":
        w = 1 + 0.35 * (y > 2 * sd).float()
        return (w * e.square())[keep].clamp_max(1e6).mean()
    return e[keep].square().clamp_max(1e6).mean()


class Calibrated(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c["width"]
        self.phys = c["kind"] == "waterbalance"
        self.day = nn.Sequential(
            nn.Linear(1024, n // 2), nn.LayerNorm(n // 2), nn.SiLU()
        )
        self.hour = nn.Sequential(
            nn.Linear(256, n // 2), nn.LayerNorm(n // 2), nn.SiLU()
        )
        self.net = nn.Sequential(
            nn.Linear(n + 25 + 3 * (len(EDGES) - 1) + 26 + 2, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, n),
            nn.SiLU(),
            nn.Linear(n, 8),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t, h, w, s, b, d, mask):
        p = self.net(
            torch.cat(
                [
                    self.day(t),
                    self.hour(h),
                    w,
                    s,
                    b.log1p()[:, None],
                    d.log1p()[:, None],
                ],
                dim=1,
            )
        )
        ratio = (w[:, -10:-5] * p[:, :5].softmax(1)).sum(1)
        if self.phys:
            scale = ratio * p[:, 5].sigmoid() + 1.5 * torch.tanh(p[:, 6])
        else:
            scale = 2.5 * torch.tanh(p[:, 6] / 2.5)
        y = (b + 0.1) * scale.exp() - 0.1 + (1 + d.sqrt()) * p[:, 7]
        return torch.where(mask, y, b)


class Routed(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.style = c["routing"]
        self.kind = c["kind"]
        n = c["width"]
        stem = n // 2
        self.teacher = nn.Sequential(
            nn.Linear(1024, stem), nn.LayerNorm(stem), nn.SiLU()
        )
        self.hour = nn.Sequential(nn.Linear(256, stem), nn.LayerNorm(stem), nn.SiLU())
        if self.style == "filters":
            lag = torch.arange(240, -1, -1).float()
            centers = torch.expm1(torch.linspace(0, 5.45, 24))
            weights = (
                -0.5
                * ((lag[:, None] - centers) / (1 + centers[None, :] * 0.35)).square()
            )
            self.kernel = nn.Parameter(weights.clamp(min=-20))
            route = 72
        else:
            self.patch = nn.Linear(12 * 3, 24)
            self.mixer = nn.Sequential(nn.Linear(20, 12), nn.SiLU(), nn.Linear(12, 4))
            route = 96
        features = stem * 2 + 3 * (len(EDGES) - 1) + 25 + 2 + route
        self.head = nn.Sequential(
            nn.Linear(features, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, n),
            nn.SiLU(),
            nn.Linear(n, 2),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, t, h, w, s, b, d, mask):
        bins, seq = w.split([3 * (len(EDGES) - 1), 723], dim=1)
        seq = seq.reshape(-1, 241, 3)
        if self.style == "filters":
            route = (seq.transpose(1, 2) @ self.kernel.softmax(dim=0)).flatten(1)
        else:
            patches = F.silu(self.patch(seq[:, 1:].reshape(-1, 20, 36)))
            route = self.mixer(patches.transpose(1, 2)).flatten(1)
        inp = torch.cat(
            (
                self.teacher(t),
                self.hour(h),
                bins,
                s,
                b.log1p()[:, None],
                d.log1p()[:, None],
                route,
            ),
            dim=1,
        )
        p, a = self.head(inp).unbind(1)
        anchor = d if self.kind == "prior" else b
        depth = (
            (anchor + 0.15) * torch.exp(2.5 * torch.tanh(p / 2.5))
            - 0.15
            + (1 + d.sqrt()) * a
        )
        return torch.where(mask, depth, b)


class Recurrent(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.kind = c["kind"]
        self.width = c["width"]
        self.patch = c.get("patch", 12)
        self.statics = nn.Sequential(nn.Linear(25, 16), nn.SiLU())
        self.daily = nn.GRU(3 + 16, 48, batch_first=True)
        self.bridge = nn.Linear(48, self.width)
        self.hour = nn.GRU(3 * self.patch + 16, self.width, batch_first=True)
        self.proj = nn.Sequential(nn.Linear(1024, 64), nn.LayerNorm(64), nn.SiLU())
        self.out = nn.Sequential(
            nn.Linear(self.width + 64 + 16 + 3 + 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(128, 3),
        )
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, t, h, w, s, b, d, mask):
        _, hours, days = w.split((3 * (len(EDGES) - 1), 723, 102), dim=1)
        st = self.statics(s)
        hours = hours.view(-1, 241, 3)
        hp = hours[:, 1:].reshape(len(b), 240 // self.patch, 3 * self.patch)
        dp = days.view(-1, 34, 3)

        def join(a):
            return torch.cat((a, st[:, None].expand(-1, a.shape[1], -1)), dim=2)

        with torch.autocast(w.device.type, dtype=torch.bfloat16, enabled=w.is_cuda):
            _, hd = self.daily(join(dp))
            _, hh = self.hour(join(hp), self.bridge(hd).contiguous())
        p, m, k = self.out(
            torch.cat(
                [
                    hh[0].float(),
                    self.proj(t),
                    st,
                    hours[:, -1],
                    b.log1p()[:, None],
                    d.log1p()[:, None],
                ],
                1,
            )
        ).unbind(1)
        # A direct nonnegative runoff-depth branch can recover when both physical priors are biased.
        free = F.softplus(p) * (1 + d.sqrt())
        anchor = d if self.kind == "prior" else b
        calibrated = (anchor + 0.05) * torch.exp(2 * torch.tanh(k / 2)) - 0.05
        pred = torch.lerp(free, calibrated, m.sigmoid())
        return torch.where(mask, pred, b)


class MultiScale(nn.Module):
    def __init__(self, c, scale, runoff_index):
        super().__init__()
        n = c["width"]
        self.kind = c["kind"]
        self.stat = nn.Sequential(nn.Linear(25, 16), nn.SiLU())
        self.encode = nn.Sequential(
            nn.Linear(1024, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(c["drop"])
        )
        self.day = nn.GRU(19, 48, batch_first=True)
        self.initialize = nn.Linear(48 + 64, n * 2)
        self.route = nn.LSTM(9 + 16, n, batch_first=True)
        self.recent = nn.LSTM(3 + 16, n, batch_first=True)
        self.update = nn.Linear(n + 64, 2 * n)
        self.out = nn.Sequential(
            nn.Linear(n + 64 + 16, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(96, 3),
        )
        self.scale = scale
        self.ri = runoff_index

    def forward(self, t, h, w, s, b, d, mask):
        now, early = self.encode(t[:, :1024]), self.encode(t[:, 1024:])
        _, hours, days = w.split((3 * (len(EDGES) - 1), 723, 102), dim=1)
        hours = hours.view(-1, 241, 3)
        st = self.stat(s)

        def inp(x):
            return torch.cat((x, st[:, None].expand(-1, x.shape[1], -1)), 2)

        with torch.autocast(w.device.type, dtype=torch.bfloat16, enabled=w.is_cuda):
            _, v = self.day(inp(days.view(-1, 34, 3)))
            state = (
                self.initialize(torch.cat((v[0], early), 1))
                .tanh()
                .unsqueeze(0)
                .chunk(2, dim=-1)
            )
            _, state = self.route(
                inp(hours[:, :216].reshape(-1, 72, 9)),
                tuple(x.contiguous() for x in state),
            )
            _, (ha, ca) = self.recent(inp(hours[:, 216:-1]), state)
            delta = self.update(torch.cat((ha[0], now), 1)).tanh().unsqueeze(0)
            dh, dc = delta.chunk(2, dim=-1)
            z, _ = self.recent(inp(hours[:, -1:]), (ha + 0.3 * dh, ca + 0.3 * dc))
        y, a, k = self.out(torch.cat((z[:, 0].float(), now, st), 1)).unbind(1)
        climate = (
            (
                s[:, self.ri] * self.scale["static_std"][self.ri]
                + self.scale["static_mean"][self.ri]
            )
            / 365
        ).clamp(0.05, 12.0)
        raw = climate * F.softplus(y)
        if self.kind == "direct":
            pred = raw
        else:
            prior = (d + 0.05) * torch.exp(2 * torch.tanh(k / 2)) - 0.05
            pred = torch.lerp(raw, prior, a.sigmoid())
        return torch.where(mask, pred, b)


class MTSAdapter(nn.Module):
    is_mts_adapter = True

    def __init__(self, c, source, sc):
        super().__init__()
        n = c["width"]
        r = c["rank"]
        self.kind = c["kind"]
        for k in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            self.register_buffer(k, source["lstm." + k])
        self.register_buffer("oldW", source["head.weight"])
        self.register_buffer("oldB", source["head.bias"])
        self.qmean = sc["qmean"]
        self.qsd = sc["qscale"]
        self.teacher = nn.Sequential(
            nn.Linear(66, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(32, r),
        )
        self.control = nn.Parameter(torch.zeros(1024, r))
        self.down = nn.Parameter(torch.randn(r, 256) * 0.02)
        self.up = nn.Parameter(torch.zeros(1024, r))
        self.st = nn.Sequential(nn.Linear(25, 16), nn.SiLU())
        self.readout = nn.Sequential(
            nn.Linear(256 + r + 16 + 16 + 3, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, 5),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x):
        weather, state, phase, mem, s, area, clim = x
        z = self.teacher(phase)
        static = self.st(s)
        inp = torch.cat((weather, s[:, None].expand(-1, 48, -1), z), 2)
        h, c = state.chunk(2, 1)
        w = torch.cat((self.weight_ih_l0, self.control), 1)
        rec = self.weight_hh_l0 + self.up @ self.down
        with torch.autocast(inp.device.type, dtype=torch.bfloat16, enabled=inp.is_cuda):
            out, _, _ = torch._VF.lstm(
                inp,
                (h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous()),
                [w, rec, self.bias_ih_l0, self.bias_hh_l0],
                True,
                1,
                0.0,
                self.training,
                False,
                True,
            )
        context = out[:, -24:].float()
        prior = phase[:, -24:, 64].expm1().clamp(0, 150)
        original = (
            (
                nn.functional.linear(context, self.oldW, self.oldB).squeeze(2)
                * self.qsd
                + self.qmean
            )
            / area[:, None]
        ).clamp(0, 500)
        vec = torch.cat(
            (
                context,
                z[:, -24:],
                static[:, None].expand(-1, 24, -1),
                mem,
                original.log1p()[:, :, None],
                prior.log1p()[:, :, None],
                clim.log1p()[:, None, None].expand(-1, 24, -1),
            ),
            2,
        )
        a, b, blend, offset, pool = self.readout(vec).unbind(2)
        routed = (original + 0.08) * torch.exp(1.8 * torch.tanh(a / 1.8)) - 0.08
        teacher = (prior + 0.08) * torch.exp(2 * torch.tanh(b / 2)) - 0.08
        free = (
            torch.lerp(routed, teacher, blend.sigmoid())
            + (clim[:, None] + 0.1).sqrt() * offset
        ).clamp_min(0)
        gate = (
            0.85 * torch.sigmoid(pool)
            if self.kind == "block_mts_blend"
            else torch.zeros_like(pool)
        )
        return free, gate


class HydroBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c["width"]
        self.kind = c["kind"]
        self.st = nn.Sequential(nn.Linear(25, 16), nn.SiLU())
        self.t = nn.Sequential(
            nn.Linear(64, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(c["drop"])
        )
        self.slow = nn.GRU(32 + 16 + 18 + 2, n, batch_first=True)
        self.fast = nn.GRU(32 + 16 + 3 + 2, n, batch_first=True)
        self.readout = nn.Sequential(
            nn.Linear(n + 32 + 16 + 16 + 3, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, 4),
        )

    def forward(self, x):
        met, tokens, state, st, clim = x
        st = self.st(st)
        z = self.t(tokens[:, :, :64])
        td = tokens[:, :, 64:66]

        def ex(s, n):
            return s[:, None].expand(-1, n, -1)

        older = met[:, :216].reshape(len(met), 36, 18)
        inp = torch.cat((older, z[:, :36], td[:, :36], ex(st, 36)), 2)
        recent = torch.cat((met[:, 216:], z[:, 36:], td[:, 36:], ex(st, 48)), 2)
        with torch.autocast(inp.device.type, dtype=torch.bfloat16, enabled=inp.is_cuda):
            _, h = self.slow(inp)
            h, _ = self.fast(recent, h)
        hr = h[:, -24:].float()
        phase = tokens[:, -24:, 64].expm1().clamp(0, 150)
        raw = self.readout(
            torch.cat((hr, z[:, -24:], ex(st, 24), state, met[:, -24:]), 2)
        )
        a, b, c, k = raw.unbind(2)
        direct = F.softplus(a) * clim[:, None]
        center = (phase + 0.12) * (2.5 * torch.tanh(b / 2.5)).exp() - 0.12
        free = torch.lerp(direct, center, c.sigmoid()).clamp_min(0)
        gate = 0.8 * k.sigmoid() if self.kind == "block_mix" else torch.zeros_like(k)
        return free, gate


class Curve(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c["width"]
        self.kind = c["kind"]
        self.state = nn.Sequential(
            nn.Linear(155, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(c["drop"])
        )
        self.net = nn.Sequential(
            nn.Linear(25 + 45 + 32 + len(LAGS) * 5 + 7, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, n),
            nn.SiLU(),
            nn.Linear(n, 2 * len(LAGS) + 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q, w, s, hy, v, history):
        vals, ok = history
        ref = q[:, :6].mean(1)
        lv = vals.log1p()
        norm = (lv - lv[:, :1]).clamp(-4, 4)
        raw = self.net(
            torch.cat(
                (
                    q.log1p(),
                    w,
                    s,
                    self.state(hy),
                    lv.flatten(1),
                    norm.flatten(1),
                    ok.float(),
                ),
                1,
            )
        )
        lag, trend, scale, bias, gate = raw.split([len(LAGS), len(LAGS), 1, 1, 1], 1)
        # A weighted causal lag corrects an early peak. Bounded signed extrapolation permits later forecasts to advance on a rising limb.
        z = vals[:, :, 0]
        rel = z - ref[:, None]
        moved = (rel * lag.masked_fill(~ok, -1e6).softmax(1)).sum(1) * gate[
            :, 0
        ].sigmoid()
        rate = (rel / (1 + z + ref[:, None]) * trend.tanh() * ok).mean(1)
        depth = (ref + moved + 0.05) * torch.exp(
            2 * torch.tanh(rate * 2 + scale[:, 0] / 2)
        ) - 0.05
        if self.kind == "curve_free":
            depth = depth + (ref + 0.05).sqrt() * bias[:, 0]
        return torch.where(v, depth, ref)


class Provisional(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c["width"]
        self.kind = c["kind"]
        self.state = nn.Sequential(
            nn.Linear(155 + 32, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(c["drop"])
        )
        self.fuse = nn.Sequential(
            nn.Linear(48 + 25 + 45 + 7 + 4, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, n),
            nn.SiLU(),
            nn.Linear(n, 8),
        )

    def forward(self, q, w, s, h, v, pack):
        p = self.fuse(
            torch.cat(
                (
                    self.state(torch.cat((h, pack[:, 4:].clamp(-10, 10)), 1)),
                    s,
                    w,
                    q.log1p(),
                    pack[:, :4],
                ),
                1,
            )
        )
        mix = p[:, :4].softmax(1)
        daily = (mix * pack[:, :4].expm1()).sum(1)
        old = q[:, :6].mean(1)
        y = (
            (daily + 0.13) * torch.exp(2.5 * torch.tanh(p[:, 4] / 2.5))
            - 0.13
            + (daily + 0.1).sqrt() * p[:, 5]
        )
        weight = (
            p[:, 6].sigmoid() if self.kind == "provisional_mix" else torch.zeros_like(y)
        )
        base = (
            (old + 0.12) * torch.exp(0.6 * torch.tanh(p[:, 7])) - 0.12
            if self.kind == "provisional_mix"
            else old
        )
        return torch.where(v, torch.lerp(y, base, weight), old)


def kernel_basis(steps, centers):
    lag = torch.arange(steps).float()[:, None]
    bank = []
    for spread in (0.4, 1.0):
        width = (centers * 0.5 + 1) * spread
        weights = torch.exp(-0.5 * ((lag - centers) / width).square())
        bank.append(weights / weights.sum(0))
    return torch.cat(bank, dim=1)


class Reservoir(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c["width"]
        self.kind = c["kind"]
        self.register_buffer(
            "kh",
            kernel_basis(
                241, torch.tensor([0.0, 1.0, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0, 168.0])
            ),
        )
        self.register_buffer(
            "kd",
            kernel_basis(180, torch.tensor([1.0, 3.0, 7.0, 14.0, 30.0, 60.0, 120.0])),
        )
        self.z = nn.Sequential(nn.Linear(155, 48), nn.LayerNorm(48), nn.SiLU())
        self.regional = nn.Sequential(
            nn.Linear(25 + 48 + 45, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, n),
            nn.SiLU(),
        )
        self.params = nn.Linear(n, 18 + 14 + 8)
        self.learned = nn.Sequential(
            nn.Linear(n + 4 * 32, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def project_forcing(self, pair):
        fast, slow = pair
        return fast.transpose(1, 2) @ self.kh, slow.transpose(1, 2) @ self.kd

    def forward(self, q, w, s, h, v, pair, projected=False):
        features = pair if projected else self.project_forcing(pair)
        return self.forward_projected(q, w, s, h, v, *features)

    def forward_projected(self, q, w, s, h, v, fh, sd):
        r = self.regional(torch.cat((s, self.z(h), w), 1))
        p = self.params(r)
        wh, wd, cp = p.split((18, 14, 8), 1)
        hr = (fh * wh.softmax(1)[:, None]).sum(2)
        dy = (sd * wd.softmax(1)[:, None]).sum(2)
        quick = (
            24
            * (
                torch.lerp(hr[:, 0], hr[:, 2], 0.3 * cp[:, 0].sigmoid())
                + hr[:, 1] * cp[:, 1].sigmoid()
            )
            * cp[:, 2].sigmoid()
        )
        recharge = (
            dy[:, 0]
            + torch.lerp(dy[:, 1], dy[:, 2], cp[:, 3].sigmoid())
            - 0.4 * dy[:, 3] * cp[:, 4].sigmoid()
        ).clamp_min(0)
        teacher = h[:, 20].expm1().clamp(0, 150)
        slowflow = torch.lerp(recharge, teacher, cp[:, 5].sigmoid()) * torch.exp(
            1.5 * cp[:, 6].tanh()
        )
        logadj = self.learned(
            torch.cat(
                (
                    r,
                    fh.flatten(1).clamp_min(0).log1p(),
                    sd.flatten(1).clamp_min(0).log1p(),
                ),
                1,
            )
        )[:, 0]
        free = (quick + slowflow + 0.03) * torch.exp(1.7 * logadj.tanh()) - 0.03
        base = q[:, :6].mean(1)
        mixed = (
            torch.lerp(free, base, 0.8 * cp[:, 7].sigmoid())
            if self.kind == "reservoir_mix"
            else free
        )
        return torch.where(v, mixed, base)


class Trajectory(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = c["width"]
        self.kind = c["kind"]
        self.st = nn.Sequential(nn.Linear(25, 16), nn.SiLU())
        self.token = nn.Sequential(nn.Linear(69, 48), nn.LayerNorm(48), nn.SiLU())
        if self.kind == "route_gru":
            self.core = nn.GRU(64, n, batch_first=True)
        else:
            self.tconv = nn.Sequential(
                nn.Conv1d(64, 64, 3, padding=2, dilation=2),
                nn.SiLU(),
                nn.Conv1d(64, 64, 5, padding=8, dilation=4),
                nn.SiLU(),
            )
            self.pools = nn.Linear(64, 8)
            self.reduce = nn.Linear(8 * 64, n)
        self.out = nn.Sequential(
            nn.Linear(n + 16 + 45 + 16 + 7 + 3, n),
            nn.LayerNorm(n),
            nn.SiLU(),
            nn.Dropout(c["drop"]),
            nn.Linear(n, 3),
        )

    def forward(self, q, w, s, hy, v, seq):
        st = self.st(s)
        t = torch.cat((self.token(seq), st[:, None].expand(-1, seq.shape[1], -1)), 2)
        if self.kind == "route_gru":
            with torch.autocast(t.device.type, dtype=torch.bfloat16, enabled=t.is_cuda):
                _, h = self.core(t)
            pooled = h[0].float()
        else:
            h = t + self.tconv(t.transpose(1, 2)).transpose(1, 2)
            gate = self.pools(h).softmax(1)
            pooled = self.reduce(torch.bmm(gate.transpose(1, 2), h).flatten(1))
        a, b, c = self.out(
            torch.cat((pooled, st, w, hy[:, :16], q.log1p(), hy[:, 20:23]), 1)
        ).unbind(1)
        ref = q[:, :6].mean(1)
        prior = hy[:, 20].expm1().clamp(0, 100)
        forecast = (
            (prior + 0.2) * torch.exp(2.5 * torch.tanh(a / 2.5))
            - 0.2
            + (1 + prior.sqrt()) * b
        )
        return torch.where(v, torch.lerp(forecast, ref, c.sigmoid()), ref)


def objective(pred, b, c):
    y = b[5] / b[6]
    sd = (b[8] / b[6]).clamp_min(0.025)
    error = (pred - y) / (sd + 0.13)
    wt = 1 + 0.4 * (y > sd * 2) if c["loss"] == "peak" else torch.ones_like(y)
    loss = (error.square() * wt).clamp_max(1e5).mean()
    if c["loss"] == "mixed":
        loss = (
            loss
            + 0.1
            * (
                ((pred.clamp_min(0) + 0.05).sqrt() - (y + 0.05).sqrt()).square()
                / (sd + 0.13)
            ).mean()
        )
    return loss
