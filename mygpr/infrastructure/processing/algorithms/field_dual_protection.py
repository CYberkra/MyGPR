"""Frozen surface-preservation head and early-time native replay."""

from dataclasses import replace

import numpy as np

from .frozen_v2.coordinates import physical_view, received_period
from .frozen_v2.inference import CHECKPOINT_SHA256, _configure_model, _native_output, _nearest, encoding_workspace
from .frozen_v2.native_filters import decompose

GATED = {"early_mean_half": 0.5, "early_mean_quarter": 0.25}


def choose_dual(field, t, x, height, weights, baseline, check_cancel):
    if weights["v2_sha256"].item() != CHECKPOINT_SHA256:
        raise ValueError("双保护检测到不匹配的冻结 V2 编码器")
    ground = 2 * height / 299792458.0
    period = received_period(field, t)
    if not 0 < period < 200e-9 or not np.any(field) or np.any(ground > t[-1]):
        raise ValueError("双保护需要可识别的接收周期，且逐道几何地表到时应在记录时窗内")
    torch, model, checkpoint, _ = _configure_model(baseline)
    view = physical_view(field, t, x, grid_dx_m=checkpoint["grid_dx_m"],
                         time_step_s=checkpoint["time_step_s"], max_frequency_hz=8e8, include_scale=False)
    times = view["time_s"]
    surface = _nearest(times, ground[None, :] + np.array([-.5, 0., .5])[:, None] * period)
    nearest_x = _nearest(view["distance_m"], x)
    early_rows = times <= t[0] + 4 * period
    middle_rows = times <= t[0] + 8 * period
    image = torch.from_numpy(view.pop("features"))[None]
    summary = np.empty((len(x), 7 * model.merge.out_channels), dtype=float)
    with torch.inference_mode(), encoding_workspace(torch, model, image.shape[-2:]) as workspace:
        encoded = model.encode_tiled(image, (192, 512), check_cancel, out=workspace)[0].numpy()
        del image
        for start in range(0, len(x), 64):
            check_cancel()
            sl = slice(start, start + 64)
            values = encoded[:, :, nearest_x[sl]].astype(float)
            early, middle = values[:, early_rows], values[:, middle_rows]
            base = np.concatenate((early.mean(1), early.max(1), middle.mean(1), values.mean(1)), axis=0).T
            marked = np.concatenate([values[:, rows, np.arange(values.shape[-1])].T for rows in surface[:, sl]], axis=1)
            summary[sl] = np.column_stack((base, marked))
    features = np.column_stack((summary, (ground - t[0]) / period, np.gradient(ground, x) * 1e9))
    normalized = np.clip((features - weights["arrival_center"]) / weights["arrival_scale"], -4, 4)
    design = np.column_stack((np.ones(len(features)), normalized))
    actions = tuple(weights["actions"].tolist())
    costs = np.maximum(0, np.expm1(design @ weights["arrival_coef"])).reshape(len(x), len(actions), 3)
    conservative = costs[:, actions.index("early_mean_half"), 2][:, None]
    worst = costs[..., :2].max(axis=-1)
    choice = np.argmin(np.where(costs[..., 2] <= conservative + 1e-10, worst, np.inf), axis=1)
    return actions, choice, ground, period


def apply_dual(field, t, x, plan, base, check_cancel):
    actions, choice, ground, period = plan
    out, ids = base.waveform.copy(), base.choices.copy()
    menu = base.actions + tuple(action for action in actions if action not in base.actions)
    apply = t[:, None] <= ground + 1.5 * period
    active = [actions[i] for i in np.unique(choice)]
    factors = decompose(field) if any(action.startswith("svd_") for action in active) else None
    dt, dx = float(np.median(np.diff(t))), float(np.median(np.diff(x)))
    for i in np.unique(choice):
        check_cancel()
        name = actions[i]
        if name in GATED:
            stop = float(ground.min()) - GATED[name] * period
            taper = .5 - .5 * np.cos(np.pi * np.clip((stop - t) / (.25 * period), 0., 1.))
            waveform = field - (np.median(field, axis=1) * taper)[:, None]
        else:
            waveform = _native_output(field, name, dt, dx, factors, True, check_cancel)
        mask = apply & (choice == i)[None, :]
        out[mask], ids[mask] = waveform[mask], menu.index(name)
    return replace(base, waveform=out, choices=ids, actions=menu), {
        "applied_samples": int(np.count_nonzero(apply)),
        "received_period_ns": period * 1e9,
        "application_limit_periods_after_surface": 1.5,
    }
