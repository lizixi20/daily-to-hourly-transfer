"""Daily teacher windows and fold-specific PCA of the four state components."""

import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import lfilter


@torch.no_grad()
def rolling_states(weather, static, teacher, center, scale, available):
    """Input hour 0 starts at local midnight. An end time is exclusive."""
    sites, hours, channels = weather.shape
    days = hours // 24
    if hours % 24 or channels != 3 or available.shape != (sites, days, 4):
        raise ValueError("Expected complete local days and four phase flags per day.")
    states = weather.new_zeros((sites, days, 4, 1024), dtype=torch.float16)
    valid = torch.zeros_like(available, dtype=torch.bool)
    for site in range(sites):
        raw = weather[site]
        prefix = F.pad(raw.nan_to_num().double().cumsum(0), (0, 0, 1, 0))
        missing = F.pad((~raw.isfinite().all(1)).int().cumsum(0), (1, 0))
        for phase in range(4):
            # The midnight anchor for day j ends at the start of day j+1.
            ends = (torch.arange(days, device=raw.device) + 1) * 24 + 6 * phase
            inside = (ends >= 366 * 24) & (ends <= hours) & available[site, :, phase]
            indices = torch.where(inside)[0]
            indices = indices[
                missing[ends[indices]] == missing[ends[indices] - 366 * 24]
            ]
            for batch in indices.split(16):
                if not len(batch):
                    continue
                stops = (
                    ends[batch, None] + torch.arange(-365, 1, device=raw.device) * 24
                )
                daily = (prefix[stops] - prefix[stops - 24]).float()
                daily[:, :, 2] /= 24
                inputs = torch.cat(
                    (
                        (daily - center) / scale,
                        static[site].expand(len(batch), 366, -1),
                    ),
                    2,
                )
                _, (hp, cp) = teacher(inputs[:, :-1])
                _, (h, c) = teacher(inputs[:, -1:], (hp, cp))
                states[site, batch, phase] = torch.cat((h, c, h - hp, c - cp), 2)[
                    0
                ].half()
                valid[site, batch, phase] = True
    return states.flatten(0, 1), valid.flatten(0, 1)


def fit_basis(states, valid, training_days):
    training_days = torch.unique(training_days)
    x = states[training_days[valid[training_days, 0]], 0].float().cpu().numpy()
    if len(x) < 17:
        raise ValueError(
            "At least 17 covered training basin-days are needed for 16 PCA axes."
        )
    mean = x.mean(0, dtype="f8").astype("f4")
    sd = x.std(0, dtype="f8").clip(1e-5).astype("f4")
    sample = np.random.default_rng(312).choice(
        len(x), min(65536, len(x)), replace=False
    )
    z = ((x[sample] - mean) / sd).clip(-8, 8).reshape(-1, 4, 256)
    center = z.mean(0)
    projections = []
    for i in range(4):
        eig, vec = np.linalg.eigh(np.cov(z[:, i], rowvar=False))
        projections.append(vec[:, -16:] / np.sqrt(eig[-16:].clip(0.01)))
    return tuple(
        torch.as_tensor(a, dtype=torch.float32, device=states.device)
        for a in (mean, sd, center, np.stack(projections))
    )


def phase_features(states, valid, basis, head):
    mean, sd, center, proj = basis
    z = ((states.float() - mean) / sd).clamp(-8, 8).unflatten(-1, (4, 256)) - center
    projected = torch.einsum("dpgi,gik->dpgk", z, proj).flatten(2)
    readout = head(states[:, :, :256].float()).clamp_min(0)
    phase = torch.cat((projected, readout, valid.unsqueeze(-1)), dim=2).half()
    return torch.where(valid[:, :, None], phase, 0)


def weather_memory(daily):
    """Snow storage, melt, exponential rain/melt histories and climatic water balance."""
    result = np.zeros((*daily.shape[:2], 16), dtype=np.float32)
    for site, values in enumerate(daily):
        good = np.isfinite(values).all(1)
        bounds = np.flatnonzero(np.diff(np.r_[False, good, False].astype("i1")))
        for lo, hi in bounds.reshape(-1, 2):
            p, pet, t = values[lo:hi].astype("f8").T
            snow = p * np.clip((2 - t) / 4, 0, 1)
            rain = p - snow
            cols = []
            for rate in (1.5, 4.0):
                cum = np.r_[0, np.cumsum(snow - rate * t.clip(0))]
                pack = (cum - np.minimum.accumulate(cum))[1:]
                melt = (np.r_[0, pack[:-1]] + snow - pack).clip(0)
                cols.extend([np.log1p(pack), np.log1p(melt)])
                for lag in (2, 12, 60):
                    k = np.exp(-1 / lag)
                    cols.append(
                        np.log1p(lfilter([1 - k], [1, -k], rain + melt).clip(0))
                    )
            for lag in (7, 30, 120):
                k = np.exp(-1 / lag)
                cols.extend(
                    (
                        np.arcsinh(lfilter([1 - k], [1, -k], p - pet)),
                        lfilter([1 - k], [1, -k], t) / 15,
                    )
                )
            result[site, lo:hi] = np.stack(cols, axis=1)
    return torch.from_numpy(result).flatten(0, 1)
