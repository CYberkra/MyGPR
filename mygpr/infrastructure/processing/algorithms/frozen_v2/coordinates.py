"""Native configuration queries and observations on explicit physical axes."""

from dataclasses import dataclass
from fractions import Fraction
import re
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import resample_poly

FAMILIES = ("global_mean", "local_mean", "svd", "fk", "pcp")


@dataclass(frozen=True)
class NativeConfig:
    family: str
    parameter: float = 0.0

    @classmethod
    def parse(cls, name):
        if name == "global_mean":
            return cls("global_mean")
        for pattern, family in [
            (r"local_w(\d+)", "local_mean"),
            (r"svd_k(\d+)", "svd"),
            (r"fk_p(.+)", "fk"),
            (r"rpca_c(.+)", "pcp"),
        ]:
            match = re.fullmatch(pattern, str(name))
            if match:
                token = match[1]
                try:
                    value = (
                        int(token) / 100
                        if family == "pcp" and token in ("076", "080", "084")
                        else float(token.replace("p", "."))
                    )
                except ValueError:
                    break
                if not np.isfinite(value) or value <= 0:
                    break
                return cls(family, value)
        raise ValueError("unknown actual native configuration: " + str(name))

    def validate(self, nt, nx):
        if self.family == "local_mean" and (
            self.parameter != int(self.parameter) or int(self.parameter) % 2 != 1 or not 3 <= self.parameter <= nx
        ):
            raise ValueError("native mean window must be odd, >=3 and <= actual trace count")
        if self.family == "svd" and (self.parameter != int(self.parameter) or not 1 <= self.parameter <= min(nt, nx)):
            raise ValueError("native SVD rank must not exceed actual matrix dimension")

    def span_m(self, nx, dx_m):
        return (self.parameter - 1) * dx_m if self.family == "local_mean" else (nx - 1) * dx_m


def window_from_span(span_m, dx_m, nx):
    """Nearest executable odd window; report actual span rather than imply exactness."""
    if span_m <= 0 or dx_m <= 0 or nx < 3:
        raise ValueError("positive span/spacing and at least three traces required")
    upper = nx if nx % 2 else nx - 1
    w = int(np.clip(2 * round(span_m / (2 * dx_m)) + 1, 3, upper))
    return w, (w - 1) * float(dx_m)


def catalog_for_axes(
    nt,
    nx,
    dx_m,
    *,
    extra_windows=(),
    window_spans_m=None,
    svd_ranks=None,
    fk_slopes_ns_per_m=(0.5, 1.0, 2.0, 4.0),
    pcp_values=(0.5, 0.76, 1.0, 2.0),
):
    """Dataset-dependent finite budget profile, not an architectural parameter cap.

    Explicit native ranks/slopes/spans override the initial cached-data profile.
    W501 is never inserted as a global comparison baseline.
    """
    windows = set()
    if nx >= 3:
        spans = np.geomspace(2 * dx_m, (nx - 1) * dx_m, min(12, nx)) if window_spans_m is None else window_spans_m
        for span in spans:
            windows.add(window_from_span(span, dx_m, nx)[0])
        for w in extra_windows:
            NativeConfig("local_mean", float(w)).validate(nt, nx)
            windows.add(int(w))
    ranks = list(range(1, min(10, min(nt, nx) - 1) + 1) if svd_ranks is None else svd_ranks)
    for k in ranks:
        NativeConfig("svd", float(k)).validate(nt, nx)
    actions = ["global_mean"] + [f"local_w{w:02}" for w in sorted(windows)]
    actions += [f"svd_k{int(k):02}" for k in ranks] + [
        "fk_p" + str(float(v)).replace(".", "p") for v in fk_slopes_ns_per_m
    ]
    actions += ["rpca_c" + format(v, "g").replace(".", "p") for v in pcp_values]
    for name in actions:
        NativeConfig.parse(name).validate(nt, nx)
    return actions


def received_period(field, time_s):
    f = np.asarray(field, float)
    t = np.asarray(time_s, float)
    dt = float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t), dt, rtol=1e-6, atol=dt * 1e-9):
        regular = np.linspace(t[0], t[-1], len(t))
        f = np.stack([np.interp(regular, t, f[:, j]) for j in range(f.shape[1])], 1)
        dt = float(regular[1] - regular[0])
    frequencies = np.fft.rfftfreq(len(t), dt)
    power = np.square(abs(np.fft.rfft(f - f.mean(0), axis=0))).sum(1)
    power[0] = 0
    index = int(np.argmax(power))
    return float(1 / frequencies[index]) if power[index] > 0 else float(t[-1] - t[0])


def _interpolate(field, t, x, tq, xq):
    intermediate = np.stack([np.interp(tq, t, field[:, j]) for j in range(len(x))], 1)
    result = np.empty((len(tq), len(xq)), dtype=float)
    for i, row in enumerate(intermediate):
        result[i] = np.interp(xq, x, row)
    return result


def _resample_axis(field, positions, axis, requested, band):
    step = float(np.median(np.diff(positions)))
    if requested is None or requested <= step * (1 + 1e-6):
        return field, positions
    if band is None or not 0 < float(band) < 0.5 / requested:
        raise ValueError("观察网格需要抗混叠，当前采集频带或道间距超出冻结 V2 候选档范围")
    regular = np.linspace(positions[0], positions[-1], len(positions))
    if not np.allclose(positions, regular, rtol=1e-8, atol=step * 1e-6):
        field = np.stack([np.interp(regular, positions, row) for row in (field.T if axis == 0 else field)])
        if axis == 0:
            field = field.T
    step = float(regular[1] - regular[0])
    ratio = Fraction(step / float(requested)).limit_denominator(4096)
    # Linear extension covers the original endpoint even for nondividing steps.
    padding = int(np.ceil(ratio.denominator / ratio.numerator)) + 1
    last = np.take(field, [-1], axis=axis)
    delta = last - np.take(field, [-2], axis=axis)
    shape = [1] * field.ndim
    shape[axis] = padding
    extension = last + delta * np.arange(1, padding + 1).reshape(shape)
    field = resample_poly(
        np.concatenate((field, extension), axis=axis), ratio.numerator, ratio.denominator, axis=axis, padtype="line"
    )
    sampled = regular[0] + np.arange(field.shape[axis]) * step * ratio.denominator / ratio.numerator
    return field, sampled


def physical_view(
    field,
    time_s,
    distance_m,
    *,
    grid_dx_m=None,
    period_s=None,
    time_step_s=None,
    max_frequency_hz=None,
    max_wavenumber_per_m=None,
    include_scale=True,
):
    """Variable-size observation only; original operator input remains untouched.

    Native time samples are retained by default. A coarser explicitly requested
    grid requires a declared retained band and anti-alias resampling; dominant
    frequency is not a bandwidth bound. Grid extent never limits native extent.
    """
    f = np.asarray(field, float)
    t = np.asarray(time_s, float)
    x = np.asarray(distance_m, float)
    if (
        f.shape != (len(t), len(x))
        or min(f.shape) < 2
        or not np.isfinite(f).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("require finite time-by-trace field and increasing physical axes")
    period = float(received_period(f, t) if period_s is None else period_s)
    dx = float(np.median(np.diff(x)) if grid_dx_m is None else grid_dx_m)
    if period <= 0 or dx <= 0:
        raise ValueError("positive physical observation spacing required")
    native_dt = float(np.median(np.diff(t)))

    def coordinates(axis, step):
        return np.r_[np.arange(axis[0], axis[-1] - step * 1e-7, step), axis[-1]]

    tq = t.copy() if time_step_s is None else coordinates(t, float(time_step_s))
    xq = coordinates(x, dx)
    low, ta = _resample_axis(f, t, 0, time_step_s, max_frequency_hz)
    low, xa = _resample_axis(low, x, 1, dx, max_wavenumber_per_m)
    image = _interpolate(low, ta, xa, tq, xq)
    global_rms = float(np.sqrt(np.mean(f * f)))
    floor = max(global_rms * np.sqrt(np.finfo(float).eps), np.sqrt(np.finfo(float).tiny))
    local_scale = np.square(image)
    uniform_filter(local_scale, size=(5, 3), mode="nearest", output=local_scale)
    np.maximum(local_scale, floor * floor, out=local_scale)
    np.sqrt(local_scale, out=local_scale)
    features = np.empty((3, *image.shape), dtype=np.float32)
    for start in range(0, len(tq), 32):
        sl = slice(start, start + 32)
        features[0, sl] = np.arcsinh(image[sl] / local_scale[sl])
        features[1, sl] = np.log(local_scale[sl] / max(global_rms, floor))
    features[2].fill(1)
    del image
    magnitude = float(abs(f).max())
    singular = np.linalg.svd(f / magnitude, compute_uv=False) if magnitude else np.zeros(min(f.shape))
    power = singular * singular
    total = float(power.sum())
    tail = np.r_[np.cumsum(power[::-1])[::-1], 0.0] / total if total else np.zeros(len(power) + 1)
    spectrum = np.log1p(100 * np.array([tail[min(k, len(power))] for k in (1, 2, 3, 4, 6, 8, 12, 16)]))
    return dict(
        features=features,
        time_s=tq,
        distance_m=xq,
        scale=local_scale if include_scale else None,
        period_s=period,
        grid_dx_m=dx,
        grid_dt_s=float(np.median(np.diff(tq))),
        raw_shape=f.shape,
        raw_dt_s=native_dt,
        raw_dx_m=float(np.median(np.diff(x))),
        raw_span_m=float(x[-1] - x[0]),
        tail_power=tail.astype(np.float32),
        spectrum=spectrum.astype(np.float32),
        native_time_s=t,
        native_distance_m=x,
        global_RMS=global_rms,
    )


def query_codes(actions, view):
    nt, nx = view["raw_shape"]
    dx = view["raw_dx_m"]
    period = view["period_s"]
    line = max(view["raw_span_m"], dx)
    result = []
    apertures = []
    for name in actions:
        c = NativeConfig.parse(name)
        c.validate(nt, nx)
        onehot = np.eye(len(FAMILIES))[FAMILIES.index(c.family)]
        span = c.span_m(nx, dx)
        fraction = span / line
        rank = 0.0
        slope = 0.0
        regularizer = 0.0
        tail = 0.0
        if c.family == "svd":
            rank = c.parameter / min(nt, nx)
            tail = float(view["tail_power"][int(c.parameter)])
        elif c.family == "fk":
            slope = c.parameter * 1e-9 * view["grid_dx_m"] / period
        elif c.family == "pcp":
            regularizer = c.parameter / np.sqrt(max(nt, nx))
        code = np.r_[
            onehot,
            np.log1p(span / view["grid_dx_m"]),
            fraction,
            rank,
            np.log1p(slope),
            np.log(c.parameter) if c.family == "pcp" else 0.0,
            regularizer,
            tail,
        ]
        result.append(code)
        apertures.append(span)
    return np.asarray(result, np.float32), np.asarray(apertures, float)


def _configuration_order(prediction, available):
    p = np.asarray(prediction, float)
    if p.ndim != 4 or p.shape[-1] != 3 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("require finite nonnegative time-by-position-by-action consequences")
    active = np.ones(p.shape[2], bool) if available is None else np.asarray(available, bool)
    if active.shape != (p.shape[2],) or not active.any():
        raise ValueError("at least one actual native action required")
    ids = np.flatnonzero(active)
    v = p[:, :, ids]
    # lexsort's last key is primary. No baseline exception or classifier veto.
    order = np.lexsort((np.broadcast_to(ids, v.shape[:3]), v[..., 2], v[..., 1], v[..., 0]), axis=-1)
    return ids, order


def choose_configuration(prediction, available=None):
    """All configurations use identical ordering: target MSE, peak, background."""
    ids, order = _configuration_order(prediction, available)
    return ids[order[..., 0]]


def rank_configurations(prediction, available=None):
    """Keep lower-ranked choices available if a native operator is rejected."""
    ids, order = _configuration_order(prediction, available)
    return ids[order]


def native_parameter_queries(actions, view):
    """Keep real apertures/parameters; span descriptor is for local mean only."""
    codes, apertures = query_codes(actions, view)
    codes[codes[:, 1] < 0.5, 5] = 0.0
    return codes, apertures
