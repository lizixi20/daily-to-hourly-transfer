"""Causal feature windows and hourly transfer inputs."""

import torch
from torch.nn import functional as F
from members import LAGS


def cutoff(endpoint):
    # Packed segments all start at local midnight, on a multiple of 24.
    return (endpoint - 1) // 24 - 1


class TransferInputs:
    def weather(self, e, edges):
        p = self.prefix[(e + 1)[:, None] - edges]
        x = (p[:, :-1] - p[:, 1:]).float()
        x[:, :, :2] = x[:, :, :2].clamp_min(0).log1p()
        x[:, :, 2] = (x[:, :, 2] / edges.diff() - 10) / 12
        return x.flatten(1)

    def first(self, db, idx, route):
        e, pos, g = [a[idx].long() for a in db]
        sid = self.sids[g]
        day = (e - 1) // 24 - 1
        mask = self.valid[day]
        v = self.teacher[day].float()
        t = ((v - self.mean) / self.sd).clamp(-8, 8)
        q = F.linear(v[:, :256], self.tp["head.weight"], self.tp["head.bias"])[
            :, 0
        ].clamp_min(0)
        w = self.weather(e, self.edges1).half().float()
        if route == "history":
            hist = self.history[day]
            m, d = hist[:, 0], hist[:, 1]
            since = (e + 1) - 24 * (day + 1)
            change = (self.prefix[e + 1] - self.prefix[24 * (day + 1)]).float()
            phase = 2 * torch.pi * (e % 24) / 24
            extra = torch.stack(
                (
                    since / 24,
                    phase.sin(),
                    phase.cos(),
                    change[:, 0].clamp_min(0).log1p(),
                    change[:, 1].clamp_min(0).log1p(),
                    (change[:, 2] / since - 10) / 12,
                ),
                1,
            )
            w = torch.cat(
                (
                    w,
                    extra,
                    m.log1p(),
                    d.log1p(),
                    ((d + 0.1) / (m + 0.1)).log().clamp(-3, 3),
                    hist[:, 2],
                ),
                1,
            )
        elif route:
            w = torch.cat((w, self.met[e[:, None] + self.hoff].flatten(1).float()), 1)
            if route in ("recurrent", "multiscale"):
                met = (
                    self.day[e[:, None] // 24 + self.doff]
                    .float()
                    .reshape(len(e), 34, 5, 3)
                    .mean(2)
                )
                w = torch.cat((w, met.flatten(1)), 1)
            if route == "multiscale":
                old = (day - 10).clamp_min(0)
                valid = (old >= self.startdays[g]) & self.valid[old]
                t = torch.cat(
                    (
                        t,
                        ((self.teacher[old].float() - self.mean) / self.sd).clamp(-8, 8)
                        * valid[:, None],
                    ),
                    1,
                )
        h = self.hidden[pos]
        return (
            t,
            h.float(),
            w,
            self.fullstatic[sid].bfloat16().float().clamp(-6, 6),
            self.base[pos].clamp_min(0) * 24,
            q,
            mask,
            self.q[e],
            self.area[sid],
            sid,
            self.sdev[sid],
        )

    def curve_input(self, db, idx):
        e = db[0][idx]
        g = db[2][idx].long()
        look = e[:, None] - torch.tensor(LAGS, dtype=torch.int32, device=self.dev)
        loc = torch.searchsorted(db[0], look).clamp_max(len(db[0]) - 1)
        ok = (db[0][loc] == look) & (look >= 24 * self.startdays[g, None])
        pred = db[1][loc]
        p = torch.stack((pred[:, :, :6].mean(2), pred[:, :, 6]), 2) * 24
        return torch.where(ok[:, :, None], p, p[:, :1]), ok

    def partial_input(self, db, idx):
        e = db[0][idx].long()
        g = db[2][idx].long()
        sid = self.sids[g]
        day = (e - 1) // 24 - 1
        hc = self.teacher[day].float()
        h, c = hc[:, :256], hc[:, 256:512]
        p = self.tp
        wi = p["lstm.weight_ih_l0"]
        gates = F.linear(
            h, p["lstm.weight_hh_l0"], p["lstm.bias_ih_l0"] + p["lstm.bias_hh_l0"]
        ) + F.linear(self.teacherstatic[sid], wi[:, 3:])
        met = (provisional_weather(self, e) - self.teacher_mean) / self.teacher_std
        i, f, g, o = (gates[:, None] + F.linear(met, wi[:, :3])).chunk(4, 2)
        cell = f.sigmoid() * c[:, None] + i.sigmoid() * g.tanh()
        hid = o.sigmoid() * cell.tanh()
        ans = [
            F.linear(hid, p["head.weight"], p["head.bias"])
            .squeeze(2)
            .clamp(0, 1000)
            .log1p()
        ]
        for sc in (1, 3):
            for k, v in ((2, hid[:, sc] - h), (3, cell[:, sc] - c)):
                norm = (
                    (v - self.mean.reshape(4, 256)[k]) / self.sd.reshape(4, 256)[k]
                ).clamp(-8, 8) - self.center[k]
                ans.append(norm @ self.proj[k, :, -8:])
        z = torch.cat(ans, 1).half().float()
        return torch.where(self.valid[day, None], z, 0)

    def batch(self, db, idx):
        ix, p, seg = db
        e = ix[idx].long()
        g = seg[idx].long()
        pred = p[idx]
        sid = self.sids[g]
        factor = self.area[sid]
        q = pred / factor[:, None]
        day = cutoff(e)
        phase = ((e - 1) % 24) // 6
        cur = self.phase[day, phase].float()
        base = self.phase[day, 0].float()
        valid = base[:, -1] > 0
        cur = torch.where(cur[:, -1:] > 0, cur, base)
        z = cur[:, :64].clamp(-10, 10)
        zd = (cur[:, :64] - base[:, :64]).clamp(-10, 10)
        extra = []
        for lag in (1, 2, 4, 8, 28):
            slot = day * 4 + phase - lag
            ld = slot // 4
            lp = self.phase[ld.clamp_min(0), slot % 4].float()
            usable = (ld >= self.startdays[g]) & (lp[:, -1] > 0)
            extra.append(torch.where(usable, lp[:, -2], cur[:, -2]).log1p())
        delta = self.prefix[(e + 1)[:, None] - self.edges]
        wx = (delta[:, :-1] - delta[:, 1:]).float()
        wx[:, :, :2] = wx[:, :, :2].clamp_min(0).log1p()
        wx[:, :, 2] = (wx[:, :, 2] / self.edges.diff() - 10) / 12
        angle = ((e // 24 + self.origindate[g]).float() - 10957) * (0.01720242)
        hr = (e % 24) * (2 * torch.pi / 24)
        aux = torch.stack(
            [
                angle.sin(),
                angle.cos(),
                hr.sin(),
                hr.cos(),
                cur[:, -2].log1p(),
                base[:, -2].log1p(),
                *extra,
            ],
            1,
        )
        hydro = torch.cat((self.mem[day], aux, z, zd), dim=1)
        return (
            q,
            wx.flatten(1),
            self.static[sid],
            hydro,
            valid,
            self.q[e],
            factor,
            sid,
            self.sdev[sid],
            pred[:, :6].mean(1),
        )

    def trajectory(self, db, idx):
        e = db[0][idx].long()
        g = db[2][idx].long()
        ends = e[:, None] + torch.arange(-234, 1, 6, device=self.dev)
        d = cutoff(ends)
        slot = ((ends - 1) % 24) // 6
        safe = d.clamp_min(0)
        state = self.phase[safe, slot].float()
        fixed = self.phase[safe, 0].float()
        state = torch.where(state[:, :, -1:] > 0, state, fixed)
        ok = (d >= self.startdays[g, None]) & (state[:, :, -1] > 0)
        q = state[:, :, -2:-1].log1p()
        compact = state[:, :, :64].clamp(-8, 8)
        met = (self.prefix[ends + 1] - self.prefix[ends - 5]).float()
        met[:, :, :2] = met[:, :, :2].clamp_min(0).log1p()
        met[:, :, 2] = (met[:, :, 2] / 6 - 10) / 12
        return torch.cat(
            (
                met,
                torch.where(ok[:, :, None], compact, 0),
                torch.where(ok[:, :, None], q, 0),
                ok[:, :, None],
            ),
            2,
        )


def adapter_inputs(d, days, base_inputs):
    ends = days[:, None] * 24 + torch.arange(-24, 24, device=d.dev)
    met = (
        (d.prefix[ends + 1] - d.prefix[ends]).float() - d.mts_met_mean
    ) / d.mts_met_sd
    seg = torch.searchsorted(d.ends, days * 24, right=True)
    sid = d.sids[seg]
    _, phase, mem, _, clim = base_inputs
    return (
        met,
        d.mts_warm[days].float(),
        phase[:, -48:],
        mem,
        d.mts_static[sid],
        d.area[sid],
        clim,
    )


def day_inputs(d, days):
    dev = d.dev
    ends = days[:, None] * 24 + torch.arange(-240, 24, device=dev)
    seg = torch.searchsorted(d.ends, days * 24, right=True)
    sid = d.sids[seg]
    start = d.startdays[seg]
    # Each endpoint is guaranteed at least 180 preceding days in its own segment.
    assert (days - start >= 180).all()
    p = d.prefix[ends + 1] - d.prefix[ends]
    met = p.float()
    met[:, :, :2] = met[:, :, :2].clamp_min(0).log1p()
    met[:, :, 2] = (met[:, :, 2] - 10) / 12
    # Each 6-hour historical token is conditioned at the end of its bin. Final 48 tokens are hourly.
    anchor = torch.cat((ends[:, 5:216:6], ends[:, 216:]), 1)
    day = cutoff(anchor).clamp_min(0)
    slot = ((anchor - 1) % 24) // 6
    phase = d.phase[day, slot].float()
    phase = torch.where(phase[:, :, -1:] > 0, phase, d.phase[day, 0].float())
    ok = (day >= start[:, None]) & (phase[:, :, -1] > 0)
    phase[:, :, :64].clamp_(-8, 8)
    phase[:, :, 64] = phase[:, :, 64].clamp_min(0).log1p()
    phase = torch.where(ok[:, :, None], phase, 0)
    latest = cutoff(ends[:, -24:])
    memory = d.mem[latest]
    stat = d.static[sid]
    return (met, phase, memory, stat, d.runscale[sid]), d.phase[latest, 0, -1] > 0, sid


def splitdays(d, db, day, adapt=False):
    e = day[:, None] * 24 + torch.arange(24, device=d.dev)
    loc = torch.searchsorted(db[0], e.int()).clamp_max(len(db[0]) - 1)
    eligible = db[0][loc] == e
    x, valid, sid = day_inputs(d, day)
    if adapt:
        x = adapter_inputs(d, day, x)
    prev = db[1][loc, :6].mean(-1) / d.area[sid, None]
    obs = torch.where(eligible, d.q[e], 0) / d.area[sid, None]
    return x, valid, eligible, obs, prev, sid


def blended(free, gate, prev, valid):
    return torch.where(valid, torch.lerp(free, prev, gate), prev)


def reservoir_weather(d, db, idx):
    e = db[0][idx].long()
    seg = db[2][idx].long()
    start = d.startdays[seg]
    # The hourly and daily convolutions are causal; day zero is the last calendar day completed before origin.
    he = e[:, None] - torch.arange(241, device=d.dev)
    hourly = (d.prefix[he + 1] - d.prefix[he]).float()
    hourly[:, :, :2].clamp_(min=0)
    days = cutoff(e)[:, None] - torch.arange(180, device=d.dev)
    ok = days >= start[:, None]
    di = days.clamp(min=0)
    daily = d.rain_daily[di]
    mem = d.mem[di]
    daily = torch.cat((daily, mem[:, :, [1, 6]].expm1().clamp(0, 100)), 2)
    daily = torch.where(ok[:, :, None], daily, 0)
    temp = hourly[:, :, 2]
    rain = hourly[:, :, 0] * torch.sigmoid(1.4 * (temp - 1))
    # Last observed snowpack from meteorology only, never the current day's total.
    hd = cutoff(he).clamp(min=0)
    snow = d.mem[hd, 0].expm1().clamp(0, 2000)
    melt = torch.minimum(snow, temp.clamp(0, 18) * 0.11)
    fast = torch.stack((rain, melt, hourly[:, :, 0], hourly[:, :, 1]), dim=2)
    rain_day = daily[:, :, 0].clamp_min(0) * torch.sigmoid(1.4 * (daily[:, :, 2] - 1))
    slow = torch.stack(
        (rain_day, daily[:, :, 3], daily[:, :, 4], daily[:, :, 1].clamp_min(0)), 2
    )
    return fast, slow


def provisional_weather(d, e):
    origin = e - 1
    start = origin // 24 * 24
    hours = origin - start
    rem = 24 - hours
    observed = (d.prefix[origin] - d.prefix[start]).float()
    # Complete the day using only hours strictly before origin. Previous available days provide the same clock-hour range.
    yesterday = (d.prefix[start] - d.prefix[start - 24 + hours]).float()
    back = start[:, None] - 24 * torch.arange(1, 8, device=d.dev)
    week = (d.prefix[back + 24] - d.prefix[back + hours[:, None]]).float().mean(1)
    last = (d.prefix[origin] - d.prefix[origin - 3]).float() / 3
    decay = 3.5 * (1 - torch.exp(-rem / 3.5))
    wet = week.clone()
    wet[:, 0] = last[:, 0].clamp_min(0) * decay + week[:, 0] * (1 - decay / rem)
    wet[:, 2] = (
        week[:, 2]
        + (
            last[:, 2]
            - (d.prefix[origin - 24] - d.prefix[origin - 27]).float()[:, 2] / 3
        ).clamp(-12, 12)
        * decay
    )
    dry = week.clone()
    dry[:, 0] = 0
    daily = torch.stack(
        (observed + dry, observed + week, observed + yesterday, observed + wet), 1
    )
    daily[:, :, :2].clamp_min_(0)
    daily[:, :, 2] /= 24
    return daily
