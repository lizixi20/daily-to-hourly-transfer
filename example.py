"""Run one basin holdout using synthetic hourly series and frozen upstream interfaces."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from features import TransferInputs
from members import EDGES
from rolling import rolling_states, fit_basis, phase_features, weather_memory
from transfer import (
    RECIPE,
    fit_stage,
    stage_two_inputs,
    candidates,
    validation_weights,
    combine,
)


@torch.no_grad()
def example_inputs(path):
    with np.load(path, allow_pickle=False) as f:
        weather, static, flow, available, split = [
            torch.from_numpy(f[k])
            for k in (
                "weather",
                "attributes",
                "runoff",
                "teacher_available",
                "partition",
            )
        ]
    n, hours, _ = weather.shape
    days = hours // 24
    data = TransferInputs()
    data.dev = torch.device("cpu")
    data.area = torch.full((n,), 1 / 24.0)
    data.sids = torch.arange(n)
    data.startdays = torch.arange(n) * days
    data.ends = (data.startdays + days) * 24
    data.origindate = 10957 - data.startdays
    data.fullstatic = static
    data.static = static.clamp(-6, 6)
    data.teacherstatic = static
    data.mts_static = static
    data.runoff_index = 13
    # Synthetic standardized attributes and their example-specific affine scaling.
    means = [0.0] * 25
    stds = [1.0] * 25
    means[13], stds[13] = 365.0, 60.0
    data.scale = dict(static_mean=means, static_std=stds, qmean=0.13, qscale=0.08)
    data.runscale = ((data.static[:, 13] * 60 + 365) / 365).clamp(0.04, 12.0)
    data.q = flow.flatten()
    rain = weather.reshape(n, days, 24, 3).sum(2)
    rain[:, :, 2] /= 24
    data.rain_daily = rain.flatten(0, 1)
    data.mem = weather_memory(rain.numpy())
    data.teacher_mean = torch.tensor([6.0, 2.0, 10.0])
    data.teacher_std = torch.tensor([8.0, 1.0, 9.0])
    data.day = ((data.rain_daily - data.teacher_mean) / data.teacher_std).bfloat16()
    data.mts_met_mean = torch.tensor([0.25, 0.08, 10.0])
    data.mts_met_sd = torch.tensor([0.8, 0.06, 9.0])
    met = (weather - data.mts_met_mean) / data.mts_met_sd
    data.met = met.flatten(0, 1).bfloat16()
    data.prefix = F.pad(weather.flatten(0, 1).double().cumsum(0), (0, 0, 1, 0))
    data.edges1 = torch.tensor(EDGES)
    data.edges = torch.tensor(
        [0, 1, 2, 3, 6, 9, 12, 18, 24, 36, 48, 72, 96, 144, 192, 241]
    )
    data.hoff = torch.arange(-240, 1)
    data.doff = torch.arange(-180, -10)

    # Seeded upstream modules supply the interfaces used by the transfer heads.
    teacher = nn.LSTM(28, 256, batch_first=True).eval().requires_grad_(False)
    head = nn.Linear(256, 1).eval().requires_grad_(False)
    head.bias.fill_(2.0)
    data.tp = {
        **{"lstm." + k: v for k, v in teacher.state_dict().items()},
        **{"head." + k: v for k, v in head.state_dict().items()},
    }
    states, valid = rolling_states(
        weather, static, teacher, data.teacher_mean, data.teacher_std, available
    )
    data.teacher = states[:, 0]
    data.valid = valid[:, 0]
    data.parts = {}
    for code, name in [(1, "train"), (2, "validation"), (3, "test")]:
        sites, local = torch.where(split == code)
        if len(local) == 0 or (local < 366 * 24).any():
            raise ValueError("Expected eligible endpoints after the teacher warm-up.")
        e = sites * hours + local
        data.parts[name] = (e, e, sites)
    train = data.parts["train"]
    basis = fit_basis(states, valid, (train[0] - 1) // 24 - 1)
    data.mean, data.sd, data.center, data.proj = basis
    data.phase = phase_features(states, valid, basis, head)
    data.sdev = torch.full((n,), data.q[train[0]].std(unbiased=False).item())
    for site in torch.unique(train[2]):
        data.sdev[site] = data.q[train[0][train[2] == site]].std(unbiased=False)

    backbone = nn.LSTM(28, 256, batch_first=True).eval().requires_grad_(False)
    readout = nn.Linear(256, 1).eval().requires_grad_(False)
    data.baseline_parameters = {
        **{"lstm." + k: v for k, v in backbone.state_dict().items()},
        **{"head." + k: v for k, v in readout.state_dict().items()},
    }
    data.hidden = torch.zeros(n, hours, 256, dtype=torch.float16)
    data.base = torch.zeros(n, hours)
    data.mts_warm = torch.zeros(n, days, 512)
    # Only the synthetic upstream fixture uses a continuous hourly recurrence.
    # Record both recurrent components before the 48-hour adapter sequence.
    state = None
    for day in range(days):
        start = day * 24
        x = torch.cat(
            (met[:, start : start + 24], static[:, None].expand(-1, 24, -1)), 2
        )
        previous = torch.zeros(n, 256) if state is None else state[0][0]
        values, state = backbone(x, state)
        data.hidden[:, start : start + 24] = torch.cat(
            (previous[:, None], values[:, :-1]), 1
        )
        data.base[:, start : start + 24] = (
            readout(values).squeeze(2) * data.scale["qscale"] + data.scale["qmean"]
        ).clamp_min(0)
        if day + 2 < days:
            data.mts_warm[:, day + 2] = torch.cat((state[0][0], state[1][0]), 1)
    daily_prior = data.base.reshape(n, days, 24)[:, :, ::6].mean(2) * 24
    daily_teacher = head(data.teacher[:, :256].float()).clamp_min(0).reshape(n, days)
    ok = data.valid.reshape(n, days)
    values = torch.stack((daily_prior * ok, daily_teacher * ok, ok.float()), -1)
    sums = F.pad(values.double().cumsum(1), (0, 0, 1, 0))
    end = torch.arange(1, days + 1)
    windows = []
    for lag in (1, 3, 7, 30, 90):
        stats = sums[:, end] - sums[:, (end - lag).clamp_min(0)]
        windows.append(
            torch.cat(
                (stats[:, :, :2] / stats[:, :, 2:].clamp_min(1), stats[:, :, 2:] / lag),
                2,
            )
        )
    data.history = torch.stack(windows, -1).flatten(0, 1).float()
    data.base = data.base.flatten()
    data.hidden = data.hidden.flatten(0, 1)
    data.mts_warm = data.mts_warm.flatten(0, 1)
    return data, hours


def run(source, destination, epochs):
    torch.set_num_threads(2)
    torch.manual_seed(409)
    data, hours = example_inputs(source)
    print("Fitting the first-stage members", flush=True)
    first = fit_stage(1, data, data.parts, epochs)
    parts = {k: stage_two_inputs(data, db, first) for k, db in data.parts.items()}
    print("Fitting the second-stage members", flush=True)
    second = fit_stage(2, data, parts, epochs)
    val = parts["validation"]
    x, _ = candidates(data, val, second)
    weights = validation_weights(x.numpy(), data.q[val[0]].numpy(), val[2].numpy())
    test = parts["test"]
    matrix, covered = candidates(data, test, second)
    baseline = data.base[test[0]]
    predicted = combine(matrix, covered, baseline, weights)
    assert np.isclose(weights.sum(), 1) and matrix.shape == (len(test[0]), 17)
    assert predicted.isfinite().all() and torch.equal(
        predicted[~covered], baseline[~covered]
    )
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            (
                "synthetic_basin",
                "local_hour_index",
                "teacher_covered",
                "observed_mm_h",
                "baseline_mm_h",
                "transfer_mm_h",
            )
        )
        for i, (e, site) in enumerate(zip(test[0].tolist(), test[2].tolist())):
            writer.writerow(
                (
                    f"SYN-{site + 1}",
                    e % hours,
                    int(covered[i]),
                    float(data.q[e]),
                    float(baseline[i]),
                    float(predicted[i]),
                )
            )
    with (destination / "ensemble_weights.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(("candidate", "weight"))
        writer.writerows(zip(RECIPE["active"], weights))
    print(
        f"{len(predicted)} test hours, {int(covered.sum())} with teacher coverage. Results in {destination}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).with_name("synthetic.npz")
    )
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Maximum epochs per member, including precursors (1–50).",
    )
    args = parser.parse_args()
    if not 1 <= args.epochs <= 50:
        parser.error("--epochs must be between 1 and 50")
    run(args.data, args.output, args.epochs)
