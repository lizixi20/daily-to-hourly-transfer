"""Fit the two transfer stages, calibrate their combination, and predict runoff."""

import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
from features import splitdays, blended, reservoir_weather
from members import (
    Hybrid,
    Calibrated,
    Routed,
    Recurrent,
    MultiScale,
    MTSAdapter,
    HydroBlock,
    Curve,
    Provisional,
    Reservoir,
    Trajectory,
    loss_value,
    objective,
)

RECIPE = json.loads(Path(__file__).with_name("members.json").read_text())


def member(config, data, stage):
    if stage == 1:
        route = config.get("routing")
        if route == "multiscale":
            return MultiScale(config, data.scale, data.runoff_index)
        factory = {
            None: Hybrid,
            "history": Calibrated,
            "filters": Routed,
            "patches": Routed,
            "recurrent": Recurrent,
        }
        return factory[route](config)
    kind = config["kind"]
    if kind.startswith("block_mts"):
        return MTSAdapter(config, data.baseline_parameters, data.scale)
    if kind == "block_mix":
        return HydroBlock(config)
    if kind.startswith("reservoir"):
        return Reservoir(config)
    return {
        "curve_free": Curve,
        "provisional_flux": Provisional,
        "route_gru": Trajectory,
    }[kind](config)


def evaluate_member(net, c, stage, d, db, idx, training=False):
    if stage == 1:
        b = d.first(db, idx, c.get("routing"))
        pred = net(*b[:7])
        if training:
            return loss_value(pred, b, c)
        return torch.where(
            b[6], pred.clamp_min(0) * b[8], d.base[db[1][idx]].clamp_min(0)
        )
    kind = c["kind"]
    if kind.startswith("block_"):
        if training:
            days = idx
        else:
            endpoints = db[0][idx]
            days = torch.unique_consecutive(endpoints // 24)
        x, valid, eligible, obs, prior, sid = splitdays(
            d, db, days, getattr(net, "is_mts_adapter", False)
        )
        free, gate = net(x)
        pred = blended(free, gate, prior, valid)
        if training:
            sd = (d.sdev[sid] / d.area[sid]).clamp_min(0.025)[:, None] + 0.15
            error = (pred - obs) / sd
            weights = eligible.float()
            adj = weights[:, 1:] * weights[:, :-1]
            volume = (error * weights).sum(1) / weights.sum(1).clamp_min(1)
            return (
                (error.square().clamp_max(1e5) * weights).sum() / weights.sum()
                + c["volume"] * volume.square().clamp_max(1e5).mean()
                + c["slope"]
                * ((error[:, 1:] - error[:, :-1]).clamp(-100, 100).square() * adj).sum()
                / adj.sum().clamp_min(1)
            )
        row = torch.searchsorted(days, endpoints // 24)
        return pred[row, endpoints % 24] * d.area[sid[row]]
    b = d.batch(db, idx)
    if kind.startswith("reservoir"):
        aux = reservoir_weather(d, db, idx)
    elif kind.startswith("route_"):
        aux = d.trajectory(db, idx)
    elif kind.startswith("curve_"):
        aux = d.curve_input(db, idx)
    else:
        aux = d.partial_input(db, idx)
    pred = net(*b[:5], aux)
    if training:
        return objective(pred, b, c)
    return torch.where(b[4], pred.clamp_min(0) * b[6], b[9])


@torch.no_grad()
def predict_member(net, config, stage, data, db):
    net.eval()
    return torch.cat(
        [
            evaluate_member(net, config, stage, data, db, i)
            for i in torch.arange(len(db[0]), device=data.dev).split(64)
        ]
    )


def validation_nse(pred, data, db):
    scores = []
    observed = data.q[db[0]]
    for group in torch.unique(db[2]):
        use = db[2] == group
        y = observed[use].double()
        den = (y - y.mean()).square().sum()
        if den > 0:
            scores.append(float(1 - (pred[use] - y).square().sum() / den))
    if not scores:
        raise ValueError("No validation basin has varying observed runoff.")
    return float(np.median(scores))


def fit_stage(stage, data, parts, max_epochs=50):
    if stage not in (1, 2) or not 1 <= max_epochs <= 50:
        raise ValueError("Select stage 1 or 2 and an epoch budget from 1 to 50.")
    configs = RECIPE["first_stage" if stage == 1 else "second_stage"]
    fitted = {}
    train, val = parts["train"], parts["validation"]
    for name, c in configs.items():
        torch.manual_seed(c["seed"])
        net = member(c, data, stage).to(data.dev)
        if "init" in c:
            net.load_state_dict(fitted[c["init"]].state_dict())
        block = c["kind"].startswith("block_")
        opt = torch.optim.AdamW(
            net.parameters(),
            lr=c["lr"],
            weight_decay=0.0001 if stage == 1 else 0.01 if block else 0.0002,
        )
        best = -np.inf
        bad = 0
        for epoch in range(1, max_epochs + 1):
            net.train()
            rng = torch.Generator(device=data.dev).manual_seed(
                (213 if stage == 1 else 223 if block else 1033) + epoch
            )
            stride = c["stride"]
            if block:
                days = torch.unique_consecutive(train[0] // 24)
                sample = days[
                    torch.randperm(len(days), generator=rng, device=data.dev)[
                        : max(1, len(days) // stride)
                    ]
                ]
            else:
                count = len(train[0]) // stride
                if not count:
                    raise ValueError(
                        "The training split is smaller than the member sampling stride."
                    )
                sample = torch.arange(count, device=data.dev) * stride + torch.randint(
                    stride, (count,), generator=rng, device=data.dev
                )
                sample = sample[torch.randperm(count, generator=rng, device=data.dev)]
            torch.manual_seed(
                (4400 if stage == 1 else c["seed"] if block else 7000) + epoch
            )
            factor = (
                2
                if (
                    c.get("routing")
                    in ("filters", "patches", "recurrent", "multiscale")
                    or c["kind"].startswith(("reservoir", "route_"))
                )
                else 3
            )
            for batch in sample.split(c.get("batch", 8192) * factor):
                opt.zero_grad(set_to_none=True)
                for micro in batch.split(4 if block else 32):
                    loss = evaluate_member(
                        net, c, stage, data, train, micro, training=True
                    )
                    (loss * len(micro) / len(batch)).backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            score = validation_nse(predict_member(net, c, stage, data, val), data, val)
            if score > best:
                best, bad = score, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                bad += 1
                if bad == 3:
                    break
        if not np.isfinite(best):
            raise ValueError(f"Nonfinite validation score for {name}")
        net.load_state_dict(best_state)
        fitted[name] = net.eval().requires_grad_(False)
    return fitted


@torch.no_grad()
def stage_two_inputs(data, db, heads):
    pred = [
        predict_member(heads[n], RECIPE["first_stage"][n], 1, data, db)
        for n in RECIPE["base_order"]
    ]
    pred.append(data.base[db[1]].clamp_min(0))
    return db[0], torch.stack(pred, dim=1), db[2]


@torch.no_grad()
def candidates(data, db, heads):
    cols = [db[1][:, :6]]
    for n in RECIPE["active"][6:-1]:
        cols.append(
            predict_member(heads[n], RECIPE["second_stage"][n], 2, data, db)[:, None]
        )
    covered = data.valid[(db[0] - 1) // 24 - 1]
    reference = db[1][:, :6].mean(1)
    cols.append(torch.where(covered, 1.25 * reference, reference)[:, None])
    return torch.cat(cols, dim=1), covered


def validation_weights(predictions, observed, basin):
    x = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(observed, dtype=np.float64)
    basin = np.asarray(basin)
    if x.shape != (len(y), 17) or np.asarray(basin).shape != y.shape:
        raise ValueError("Expected 17 aligned validation predictions per target.")
    prior = np.r_[np.ones(6) / 6, np.zeros(11)]
    matrices = []
    for site in np.unique(basin):
        use = basin == site
        var = np.sum((y[use] - y[use].mean()) ** 2)
        if var == 0:
            continue
        err = x[use] - y[use, None]
        mat = err.T @ err / var
        matrices.append(mat / np.clip(prior @ mat @ prior, 0.08, 3))
    if not matrices:
        raise ValueError("No valid validation basin for ensemble calibration.")
    mat = np.mean(matrices, axis=0)

    def weights(a):
        return (1 - a.sum()) * prior + a

    def loss(a):
        w = weights(a)
        return w @ mat @ w + 0.002 * (a @ a)

    def jac(a):
        z = mat @ weights(a)
        return 2 * (z - prior @ z + 0.002 * a)

    solution = minimize(
        loss,
        np.zeros(17),
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.5)] * 17,
        constraints=[
            dict(type="ineq", fun=lambda a: 2.0 - a.sum(), jac=lambda a: -np.ones(17))
        ],
        options=dict(ftol=1e-10, maxiter=500),
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return weights(solution.x)


def combine(matrix, covered, baseline, weights):
    return torch.where(
        covered,
        (
            matrix.double()
            @ torch.as_tensor(weights, device=matrix.device, dtype=torch.float64)
        )
        .clamp_min(0)
        .to(baseline.dtype),
        baseline,
    )
