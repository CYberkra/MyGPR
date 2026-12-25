"""F-only signed B-scan operators. Coordinates are seconds and metres.

FK is a symmetric near-horizontal fan rejector, not migration. RPCA solves
min ||L||_* + lambda ||S||_1, F=L+S by two-block ADMM and returns S.
No centering, gain, alignment, target mask, or reference input is accepted.
"""

import numpy as np
from scipy import fft

VERSION = "background_methods_v1.0"


def matrix(x):
    a = np.asarray(x)
    if np.iscomplexobj(a) or a.ndim != 2 or min(a.shape) < 2:
        raise ValueError("expected real time-by-trace matrix, each dimension >=2")
    a = np.array(a, dtype=np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return a


def fk_mask(shape, dt_s, dx_m, stop_slope_ns_m):
    """Zero for |kx/f|<=p, cosine rise for p..2p, unity above 2p.

    f=0,kx!=0 passes; f=kx=0 is removed. Absolute axes ensure Hermitian
    symmetry also at the even-length Nyquist bins. No pixel-angle units.
    """
    if not all(np.isfinite(v) and v > 0 for v in (dt_s, dx_m, stop_slope_ns_m)):
        raise ValueError("positive finite spacing and slope required")
    f = np.abs(fft.fftfreq(shape[0], dt_s))[:, None]
    k = np.abs(fft.fftfreq(shape[1], dx_m))[None, :]
    ratio = np.full(shape, np.inf)
    np.divide(k, f, out=ratio, where=f > 0)
    ratio[:, 0] = 0.0
    p = stop_slope_ns_m * 1e-9
    z = np.clip((ratio - p) / p, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * z)


def fk_directional(x, dt_s, dx_m, stop_slope_ns_m, *, padding=True):
    a = matrix(x)
    nt, nx = a.shape
    if padding:
        # No amplitude window is applied. Reflect spatial edges, zero-pad time.
        tx = nx - 1
        padded_nt = fft.next_fast_len(2 * nt)
        left = (padded_nt - nt) // 2
        b = np.pad(a, ((0, 0), (tx, tx)), mode="reflect")
        b = np.pad(b, ((left, padded_nt - nt - left), (0, 0)))
    else:
        tx = left = 0
        b = a
    h = fk_mask(b.shape, dt_s, dx_m, stop_slope_ns_m)
    z = fft.ifft2(fft.fft2(b, workers=2) * h, workers=2)
    imag = float(np.max(np.abs(z.imag)))
    y = z.real[left : left + nt, tx : tx + nx].copy()
    if not np.isfinite(y).all():
        raise FloatingPointError("nonfinite FK output")
    return y, dict(
        method="fk",
        version=VERSION,
        stop_slope_ns_m=stop_slope_ns_m,
        pass_slope_ns_m=2 * stop_slope_ns_m,
        padding=padding,
        padded_shape=list(b.shape),
        max_imaginary=imag,
        relative_imaginary=imag / max(float(np.max(np.abs(a))), np.finfo(float).tiny),
    )


def independent_fk(field, dt, dx, slope):
    nt, nx = field.shape
    side = nx - 1
    padded_nt = fft.next_fast_len(2 * nt)
    left = (padded_nt - nt) // 2
    padded = np.pad(field, ((0, 0), (side, side)), mode="reflect")
    padded = np.pad(padded, ((left, padded_nt - nt - left), (0, 0)))
    freq = np.abs(np.fft.fftfreq(padded.shape[0], dt))[:, None]
    kx = np.abs(np.fft.fftfreq(padded.shape[1], dx))[None, :]
    ratios = np.full(padded.shape, np.inf)
    np.divide(kx, freq, out=ratios, where=freq > 0)
    ratios[:, 0] = 0
    threshold = slope * 1e-9
    mask = 0.5 - 0.5 * np.cos(np.pi * np.clip((ratios - threshold) / threshold, 0, 1))
    inverse = np.fft.ifft2(np.fft.fft2(padded) * mask)
    return inverse.real[left : left + nt, side : side + nx]


def soft(x, threshold):
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)


def global_mean(F):
    return F - F.mean(axis=1, keepdims=True)


def local_mean(F, w):
    if w < 3 or w % 2 != 1 or w > F.shape[1]:
        raise ValueError("Window must be an odd integer between 3 and trace count")
    n = F.shape[1]
    j = np.arange(n)
    lo, hi = np.maximum(0, j - w // 2), np.minimum(n, j + w // 2 + 1)
    prefix = np.concatenate((np.zeros((F.shape[0], 1)), np.cumsum(F, axis=1)), axis=1)
    return F - (prefix[:, hi] - prefix[:, lo]) / (hi - lo)


def decompose(F):
    # Direct uncentered, unscaled float64 reduced SVD.
    return np.linalg.svd(F, full_matrices=False)


def reconstruct_output(F, config, factors):
    if config["family"] == "identity":
        return F.copy()
    if config["family"] == "global_mean":
        return global_mean(F)
    if config["family"] == "local_mean":
        return local_mean(F, int(config["w"]))
    U, s, Vt = factors
    residual = F.copy()
    for j in range(int(config["k"])):
        residual -= (U[:, j] * s[j])[:, None] * Vt[j, :][None, :]
    return residual
