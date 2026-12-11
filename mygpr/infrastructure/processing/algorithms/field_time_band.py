"""Frozen raw-field time-band nomination and experimental forced replay."""

from dataclasses import replace

import numpy as np
from scipy.signal import hilbert
from .field_time_band_constants import BASELINE_M, C_M_PER_NS, F0_GHZ

WINDOWS = ((-1.25, -.55), (-.55, -.15), (-.15, .35), (.35, .95),
           (.95, 1.65), (1.65, 2.65), (2.65, 3.65), (3.65, 5.))
CYCLES = np.array([(start, end) for start in (.5, 1., 1.5, 2., 2.5) for end in (3.5, 4., 4.5, 5.)])
PERIOD_NS = 1 / F0_GHZ
MIN_MARGIN = -.2
ACTION = "experimental_halfspace_time_band"


def _block_summary(values):
    if not np.linalg.norm(values):
        return np.array([-12., 0., 0.])
    left, right = values[:, :-1], values[:, 1:]
    denominator = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
    neighbor = np.divide(np.sum(left * right, axis=0), denominator,
                         out=np.zeros_like(denominator), where=denominator > 0)
    rms = np.sqrt(np.mean(np.square(values)))
    coherence = np.sqrt(np.mean(np.square(values.mean(axis=1)))) / rms
    return np.array([np.log10(max(rms, 1e-12)), coherence, np.median(neighbor)])


def _ground(field, t, height):
    geometry = np.hypot(BASELINE_M, 2 * height) / C_M_PER_NS
    envelope = np.abs(hilbert(field, axis=0))
    shifts = np.arange(-PERIOD_NS, PERIOD_NS + 1e-9, np.median(np.diff(t)) / 2)
    probes = np.column_stack([np.interp(g + shifts, t, wave) for g, wave in zip(geometry, envelope.T)])
    relative = probes / np.maximum(probes.max(axis=0), np.finfo(float).tiny)
    i = int(np.median(relative, axis=1).argmax())
    return geometry + shifts[i], i in (0, len(shifts) - 1)


def _features(field, t, x, height, peak, anchor):
    amplitude = np.max(np.abs(field))
    if amplitude == 0 or min(field.shape) < 3:
        raise ValueError("时间带网络需要至少三道和有效的有符号雷达波形")
    field = field / amplitude
    sample = np.arange(WINDOWS[0][0], WINDOWS[-1][1], np.median(np.diff(t)) * F0_GHZ)
    coordinate = (t[:, None] - peak) * F0_GHZ
    if np.any(coordinate[0] >= sample[0]) or np.any(coordinate[-1] <= sample[-1]):
        raise ValueError("记录时窗没有覆盖时间带模型所需的逐道地表前后窗口")
    strict = field[(t >= 0) & (t <= 5)]
    if len(strict) < 2:
        raise ValueError("时间带模型要求 0–5 ns 内至少两个有效采样")
    aligned = np.column_stack([np.interp(sample, time, wave) for time, wave in zip(coordinate.T, field.T)])
    summaries = np.concatenate([_block_summary(aligned[(sample >= a) & (sample < b)]) for a, b in WINDOWS])
    geometry = (F0_GHZ, np.median(height), np.ptp(height), np.median(np.diff(x)),
                np.median(np.abs((x + BASELINE_M / 2) - (x - BASELINE_M / 2))),
                np.median(np.abs(np.diff(height) / np.diff(x))), np.std(peak) * F0_GHZ)
    shared = np.concatenate((geometry, _block_summary(strict), summaries))
    relative = (t - anchor) * F0_GHZ
    return np.stack([
        np.concatenate(((start, end, end - start), shared,
                        _block_summary(field[(relative >= start) & (relative < end)])))
        for start, end in CYCLES
    ])


def nominate_band(field, t_ns, x, height, weights):
    import torch
    from torch import nn

    peak, at_edge = _ground(field, t_ns, height)
    anchor = float(np.median(peak))
    features = _features(field, t_ns, x, height, peak, anchor)
    name = "raw_nonlinear::"
    z = (features - weights[name + "center"]) / weights[name + "scale"]
    network = nn.Sequential(nn.Linear(z.shape[1], 16), nn.Tanh(), nn.Linear(16, 5)).eval()
    network.load_state_dict({key: torch.from_numpy(weights[name + key]) for key in network.state_dict()})
    with torch.inference_mode():
        encoded = network(torch.tensor(z, dtype=torch.float32)).numpy().astype(float)
    encoded[:, 4] = 1 / (1 + np.exp(-np.clip(encoded[:, 4], -50., 50.)))
    before = np.arcsinh(1.)
    margins = np.column_stack((
        before - np.abs(encoded[:, :2]), np.tanh(encoded[:, 2] - before),
        np.tanh(encoded[:, 3] - np.arcsinh(.25)), 2 * encoded[:, 4] - 1,
    )).min(axis=1)
    if not np.isfinite(margins).all():
        raise ValueError("时间带网络产生了无效分数")
    top = int(margins.argmax())
    cycles = CYCLES[top]
    return {
        "proposed_cycles": cycles.tolist(),
        "proposed_band_ns": (anchor + cycles * PERIOD_NS).tolist(),
        "anchor_ns": anchor,
        "proposed_margin": float(margins[top]),
        "score_threshold": MIN_MARGIN,
        "score_pass": bool(margins[top] >= MIN_MARGIN),
        "surface_search_edge": at_edge,
        "max_abs_training_z": float(np.max(np.abs(z))),
        "proxy_frequency_mhz": F0_GHZ * 1000,
        "proxy_antenna_spacing_m": BASELINE_M,
    }


def apply_forced_band(field, t_ns, height, plan, base, check_cancel):
    from .field_time_band_template import fit_template

    template, fit = fit_template(field, t_ns, height, check_cancel)
    start, end = plan["proposed_cycles"]
    relative = (t_ns - plan["anchor_ns"]) * F0_GHZ
    ramp = np.minimum(np.clip((relative - start) / .25, 0, 1), np.clip((end - relative) / .25, 0, 1))
    weights = .5 * (1 - np.cos(np.pi * ramp))
    selected = weights > 0
    if not np.any(selected):
        raise ValueError("首选时间带没有覆盖记录中的任何样点")
    out, ids = base.waveform.copy(), base.choices.copy()
    out[selected] += weights[selected, None] * (field[selected] - template[selected] - out[selected])
    if not np.isfinite(out).all():
        raise ValueError("强制时间带产生了非有限波形")
    ids[selected] = len(base.actions)
    return replace(base, waveform=out, choices=ids, actions=(*base.actions, ACTION)), {
        **fit,
        "field_gate_status": "forced_experimental",
        "applied_samples": int(selected.sum() * field.shape[1]),
        "applied_band_ns": plan["proposed_band_ns"],
        "blend_taper_periods": .25,
        "output_to_raw_peak_ratio": float(np.max(np.abs(out)) / np.max(np.abs(field))),
    }
