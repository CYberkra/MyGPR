"""Run the archived V2 selector and assemble actual native operator outputs."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import disk_usage
from tempfile import NamedTemporaryFile, gettempdir
from time import perf_counter

import numpy as np

from .coordinates import (
    NativeConfig, catalog_for_axes, choose_configuration, native_parameter_queries, physical_view, rank_configurations,
)
from .native_filters import decompose, fk_directional, global_mean, independent_fk, local_mean, reconstruct_output
from .pcp import rpca_pcp

CHECKPOINT_SHA256 = "555c06d0d3cbc25ef08f97d7802d452c89c0c761d4488a786483642e02aac45c"
ENCODE_DISK_THRESHOLD = 1_000_000
QUERY_CELL_LIMIT = 32_768
STANDARD_PCP_BUDGET_S = 180.0
STANDARD_MENU = (
    "global_mean",
    *(f"local_w{w:02}" for w in range(3, 52, 2)),
    *(f"svd_k{k:02}" for k in range(1, 11)),
    "fk_p0p5",
    "fk_p1p0",
    "fk_p2p0",
    "fk_p4p0",
    "rpca_c0p5",
    "rpca_c1p0",
    "rpca_c2p0",
    "rpca_c076",
)


@dataclass(slots=True)
class FrozenResult:
    waveform: np.ndarray
    choices: np.ndarray
    actions: tuple[str, ...]
    rejected_actions: tuple[str, ...]
    observation_shape: tuple[int, int]
    rejection_reasons: tuple[tuple[str, str], ...] = ()


class _UnavailableNativeAction(ValueError):
    """A standard-profile action produced no certified waveform."""


def checkpoint_bytes(path: Path) -> bytes:
    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"无法读取冻结 V2 模型文件：{path}") from exc
    if sha256(blob).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("冻结 V2 模型文件校验失败，请使用登记的 MODEL_all38_frozen.pt")
    return blob


def action_menu(shape, dx_m, profile="standard", training_actions=()):
    samples, traces = shape
    if profile in {"line9", "field"}:
        if profile == "line9" and traces < 501:
            raise ValueError("营山九号复现档要求至少 501 道")
        extra_windows = (501,) if traces >= 501 else ()
        candidates = (*training_actions, *catalog_for_axes(samples, traces, dx_m, extra_windows=extra_windows))
    elif profile == "standard":
        candidates = STANDARD_MENU
    else:
        raise ValueError(f"未知的冻结 V2 候选档：{profile}")
    selected: dict[NativeConfig, str] = {}
    for action in candidates:
        spec = NativeConfig.parse(action)
        if spec.family == "local_mean" and spec.parameter > traces:
            continue
        if spec.family == "svd" and spec.parameter > min(samples, traces):
            continue
        spec.validate(samples, traces)
        selected.setdefault(spec, action)
    return tuple(selected.values())


def _nearest(source, destination):
    right = np.clip(np.searchsorted(source, destination), 0, len(source) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(source[left] - destination) <= abs(source[right] - destination), left, right)


def _configure_model(blob):
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise ValueError("冻结 V2 需要可用的 PyTorch CPU 运行环境，请参照 MyGPR 冻结 V2 试用说明") from exc
    from .network import FullResolutionConfigNetwork, query_radii

    checkpoint = torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
    if checkpoint.get("query_encoding_version") != "native_parameters_v2":
        raise ValueError("冻结 V2 模型参数编码版本不匹配")
    model = FullResolutionConfigNetwork().cpu()
    model.load_state_dict(checkpoint["state"])
    return torch, model.eval(), checkpoint, query_radii


def _native_output(field, action, dt, dx, factors, line9, check_cancel, pcp_seconds=None, strict=None):
    spec = NativeConfig.parse(action)
    if spec.family == "global_mean":
        return global_mean(field)
    if spec.family == "local_mean":
        return local_mean(field, int(spec.parameter))
    if spec.family == "svd":
        return reconstruct_output(field, {"family": "svd", "k": int(spec.parameter)}, factors)
    if spec.family == "fk":
        waveform, diagnostic = fk_directional(field, dt, dx, spec.parameter)
        if not line9:
            check_cancel()
            delta = waveform - independent_fk(field, dt, dx, spec.parameter)
            relative_error = np.linalg.norm(delta) / max(np.linalg.norm(field), np.finfo(float).tiny)
            if relative_error >= 1e-12 or diagnostic["relative_imaginary"] >= 1e-12:
                return None
        return waveform

    solver_input = field.T if line9 else field
    if pcp_seconds is None:
        pcp_seconds = 600 if line9 else STANDARD_PCP_BUDGET_S
    sparse, low, diagnostic = rpca_pcp(
        solver_input,
        spec.parameter,
        max_seconds=pcp_seconds,
        return_dual=not line9,
        check_cancel=check_cancel,
    )
    status = diagnostic["status"]
    if (line9 if strict is None else strict) and status != "converged":
        raise ValueError(f"冻结 V2 算子 {action} 未在允许范围内收敛（{status}）")
    if status != "converged":
        raise _UnavailableNativeAction(status)
    if line9:
        return sparse.T.copy()
    return sparse if _pcp_certified(field, sparse, low, spec.parameter, diagnostic) else None


def _pcp_certified(field, sparse, low, c, diagnostic):
    from scipy import linalg

    norm = float(linalg.norm(field))
    if norm == 0:
        return True  # Exact zero is the certified trivial PCP solution.
    dual = diagnostic["dual_witness"]
    lam = c / np.sqrt(max(field.shape))
    primal = linalg.norm(field - low - sparse) / norm
    spectral = linalg.svdvals(dual)[0]
    upper = float(linalg.svdvals(low).sum() + lam * np.abs(field - low).sum())
    lower = float(np.sum(dual * field))
    gap = (upper - lower) / max(abs(upper), abs(lower))
    return bool(
        primal <= 1e-7
        and spectral <= 1 + 1e-10
        and np.abs(dual).max() <= lam * (1 + 1e-10)
        and -1e-10 <= gap <= 1e-5
        and diagnostic["dual_relative"] <= 1e-5
        and abs(gap - diagnostic["relative_gap"]) < 1e-9
    )


def _query_native_choices(rows, shape, available, query, check_cancel, progress, ranking=None):
    winners = np.empty(shape, dtype=np.int16)
    stop = shape[0]
    for start in range(0, stop, rows):
        check_cancel()
        end = min(start + rows, stop)
        scores = query(slice(start, end))
        if ranking is None:
            winners[start:end] = choose_configuration(scores, available)
        else:
            ranked = rank_configurations(scores, available)
            ranking[start:end] = ranked
            winners[start:end] = ranked[..., 0]
        progress(20 + (50 * end) // stop, "正在选择背景抑制配置")
    return winners


def _cached_native_choices(ranking, available, check_cancel):
    if not np.any(available):
        raise ValueError("没有可用于整条测线的已认证原生算子")
    choices = np.empty(ranking.shape[:2], dtype=np.int16)
    rows = max(1, QUERY_CELL_LIMIT // choices.shape[1])
    for start in range(0, len(choices), rows):
        check_cancel()
        sl = slice(start, start + rows)
        block = ranking[sl]
        first = available[block].argmax(axis=-1, keepdims=True)
        choices[sl] = np.take_along_axis(block, first, axis=-1)[..., 0]
    return choices


def _assemble(field, actions, select, dt, dx, line9, check_cancel, progress, rejection_reasons=None, *, strict=None):
    strict = line9 if strict is None else strict
    available = np.ones(len(actions), dtype=bool)
    rejected = rejection_reasons if rejection_reasons is not None else {}
    output = np.empty_like(field)
    choices = select(available)
    pending = np.ones(field.shape, dtype=bool)
    factors = None
    pcp_remaining = STANDARD_PCP_BUDGET_S
    certified_pcp: dict[int, np.ndarray] = {}

    def reject(idx, reason):
        available[idx] = False
        rejected[actions[idx]] = reason

    while pending.any():
        used = np.unique(choices[pending])
        for count, idx in enumerate(used):
            check_cancel()
            if not available[idx]:
                continue
            action = actions[idx]
            progress(70 + (26 * count) // len(used), f"正在执行 {action}")
            if action.startswith("svd_") and factors is None:
                factors = decompose(field)
            if idx in certified_pcp:
                waveform = certified_pcp[idx]
            elif not strict and action.startswith("rpca_"):
                start = perf_counter()
                try:
                    waveform = _native_output(field, action, dt, dx, factors, line9, check_cancel, pcp_remaining, False)
                except _UnavailableNativeAction as exc:
                    reject(idx, str(exc))
                    waveform = None
                pcp_remaining -= perf_counter() - start
                if waveform is not None:
                    certified_pcp[idx] = waveform
                if pcp_remaining <= 0 or rejected.get(action) == "time_budget":
                    for other, name in enumerate(actions):
                        if other != idx and other not in certified_pcp and available[other] and name.startswith("rpca_"):
                            reject(other, "pcp_budget_exhausted")
                    pcp_remaining = 0.0
            else:
                waveform = _native_output(field, action, dt, dx, factors, line9, check_cancel)
            if waveform is None:
                if action not in rejected:
                    reject(idx, "certificate_failed")
            elif waveform.shape != field.shape or not np.isfinite(waveform).all():
                raise ValueError(f"冻结 V2 算子 {action} 返回无效波形")
            else:
                mask = pending & (choices == idx)
                output[mask] = waveform[mask]
                pending[mask] = False
            del waveform
        if pending.any():
            # Removing failed actions can only change winners at pending pixels.
            choices[pending] = select(available)[pending]
    return output, choices, tuple(rejected)


@contextmanager
def encoding_workspace(torch, model, shape):
    """Use reclaimable file-backed storage for the encoded whole-line tensor."""
    cells = shape[0] * shape[1]
    if cells <= ENCODE_DISK_THRESHOLD:
        yield None
        return
    size = (1, model.merge.out_channels, *shape)
    needed = int(np.prod(size)) * np.dtype(np.float32).itemsize
    if disk_usage(gettempdir()).free < needed + 64 * 2**20:
        raise ValueError(f"自动选参的临时磁盘空间不足，编码缓冲区至少需要 {needed / 2**20:.0f} MiB")
    with NamedTemporaryFile(prefix="mygpr-auto-background-") as temporary:
        temporary.truncate(needed)
        temporary.flush()
        storage = np.memmap(temporary, dtype=np.float32, mode="r+", shape=size)
        try:
            yield torch.from_numpy(storage)
        finally:
            storage.flush()
            storage._mmap.close()  # type: ignore[attr-defined]


def run_frozen_v2(field, time_s, distance_m, blob, profile, check_cancel, progress):
    torch, model, checkpoint, query_radii = _configure_model(blob)
    check_cancel()
    dx = float(np.median(np.diff(distance_m)))
    dt = float(time_s[1] - time_s[0])
    line9 = profile in {"line9", "field"}
    strict = profile == "line9"
    actions = action_menu(field.shape, dx, profile, checkpoint["actions"])
    grid_dx = checkpoint["grid_dx_m"] if line9 else 0.04
    grid_dt = checkpoint["time_step_s"] if line9 else 0.5e-9
    progress(3, "正在构建自动选参观察网格")
    view = physical_view(
        field,
        time_s,
        distance_m,
        grid_dx_m=grid_dx,
        time_step_s=grid_dt,
        max_frequency_hz=None if line9 else 8e8,
        include_scale=False,
    )
    codes, apertures = native_parameter_queries(actions, view)
    radii = query_radii(actions, view, apertures)
    coords = (_nearest(view["time_s"], time_s), _nearest(view["distance_m"], distance_m))
    features = view.pop("features")
    observation_shape = features.shape[-2:]
    rows = min(32, max(1, QUERY_CELL_LIMIT // field.shape[1]))
    reasons: dict[str, str] = {}
    with torch.inference_mode(), encoding_workspace(torch, model, observation_shape) as workspace:
        check_cancel()
        progress(10, "正在编码原始 B-scan")
        image = torch.from_numpy(features)[None]
        spectrum = torch.from_numpy(view["spectrum"])[None]
        queries = torch.from_numpy(codes)
        if line9 or observation_shape[0] * observation_shape[1] > 250_000:
            encoded = model.encode_tiled(image, (192, 512), check_cancel, out=workspace)
        else:
            encoded = model.encode(image)
        del image, features
        context_summary = model.global_context(encoded, spectrum)
        native_time, native_traces = (torch.from_numpy(indices) for indices in coords)

        def query(bounds):
            return model.query_region(encoded, spectrum, queries, radii,
                                      coordinates=(native_time[bounds], native_traces),
                                      context_summary=context_summary)[0].numpy()

        ranking = None

        def select(available):
            nonlocal ranking
            if strict:
                return _query_native_choices(rows, field.shape, available, query, check_cancel, progress)
            if ranking is None:
                ranking = np.empty((*field.shape, len(actions)), dtype=np.uint8)
                return _query_native_choices(rows, field.shape, available, query, check_cancel, progress, ranking)
            progress(70, "部分算子未通过，正在重选处理配置")
            return _cached_native_choices(ranking, available, check_cancel)

        output, choice, rejected = _assemble(field, actions, select, dt, dx, line9, check_cancel, progress, reasons,
                                             strict=strict)
    return FrozenResult(output, choice, actions, rejected, observation_shape, tuple(reasons.items()))
