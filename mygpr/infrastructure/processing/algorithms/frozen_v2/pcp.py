"""Same FK and PCP objectives; tolerance-normalized ADMM penalty balancing.

v1 is retained for the first timed-out attempt. This version changes only the
solver trajectory, not the PCP objective, scientific parameters, or tolerances.
"""

from time import perf_counter
import numpy as np
from scipy import linalg
from .native_filters import matrix, soft

def svt(a, threshold, fast=True):
    """Same nuclear-norm proximal map; Gram eigensolve only well above its floor.

    No fixed-rank approximation: every eigenvalue above threshold**2 is used.
    If the threshold approaches the square-root-epsilon accuracy floor of a
    Gram matrix, fall back to the full rectangular SVD.
    """
    if fast and threshold > 100 * np.sqrt(np.finfo(float).eps) * linalg.norm(a):
        if a.shape[0] < a.shape[1]:
            # The two orientations share the same singular values and shrinkage.
            # Use the smaller Gram matrix for a wide radar line.
            gram = a @ a.T
            values, u = linalg.eigh(gram, check_finite=False)
            keep = values > threshold**2
            s = np.sqrt(values[keep])
            u = u[:, keep]
            return (u * (1 - threshold / s)) @ (u.T @ a), s - threshold, "gram"
        gram = a.T @ a
        values, v = linalg.eigh(gram, check_finite=False)
        keep = values > threshold**2
        s = np.sqrt(values[keep])
        v = v[:, keep]
        return (a @ v * (1 - threshold / s)) @ v.T, s - threshold, "gram"
    u, s, vt = linalg.svd(a, full_matrices=False, check_finite=False)
    s = np.maximum(s - threshold, 0.0)
    return (u * s) @ vt, s, "full_svd"


def _dual_witness(dual, lam):
    ds = max(1.0, float(linalg.svdvals(dual, check_finite=False)[0]), float(np.max(np.abs(dual))) / lam)
    return dual / ds


def rpca_pcp(
    x,
    lambda_multiplier=1.0,
    *,
    max_iter=20000,
    max_seconds=180.0,
    primal_tol=1e-7,
    dual_tol=1e-5,
    gap_tol=1e-5,
    return_dual=False,
    check_cancel=None,
):
    a = matrix(x)
    if not np.isfinite(lambda_multiplier) or lambda_multiplier <= 0:
        raise ValueError("positive finite lambda multiplier required")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("positive integer max_iter required")
    if not all(np.isfinite(v) and v > 0 for v in (max_seconds, primal_tol, dual_tol, gap_tol)):
        raise ValueError("positive finite solver limits required")
    start = perf_counter()
    lam = float(lambda_multiplier / np.sqrt(max(a.shape)))
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        diag = dict(status="converged", dual_relative=0.0, relative_gap=0.0)
        if return_dual:
            diag["dual_witness"] = np.zeros_like(a)
        return a.copy(), a.copy(), diag
    m = a / scale
    norm = float(linalg.norm(m))
    mu = 1.25 / linalg.svdvals(m, check_finite=False)[0]
    low = np.zeros_like(m)
    sparse = np.zeros_like(m)
    dual = np.zeros_like(m)
    status = "max_iter"
    gap = None
    fast = True
    for it in range(1, max_iter + 1):
        if check_cancel is not None:
            check_cancel()
        argument = m - sparse + dual / mu
        low, shrunk, backend = svt(argument, 1 / mu, fast)
        if it % 100 == 0 and backend == "gram":
            exact, exact_s, _ = svt(argument, 1 / mu, False)
            difference = float(linalg.norm(low - exact) / max(linalg.norm(argument), np.finfo(float).tiny))
            if difference > 1e-11:
                fast = False
                low = exact
                shrunk = exact_s
        prev = sparse
        sparse = soft(m - low + dual / mu, lam / mu)
        residual = m - low - sparse
        dual += mu * residual
        pr = float(linalg.norm(residual)) / norm
        dr = float(mu * linalg.norm(sparse - prev)) / max(float(linalg.norm(dual)), np.finfo(float).tiny)
        if it % 25 == 0 or it == max_iter:
            lower = float(np.sum(m * _dual_witness(dual, lam)))
            upper = float(np.sum(shrunk) + lam * np.sum(np.abs(m - low)))
            gap = (upper - lower) / max(abs(upper), abs(lower), np.finfo(float).tiny)
            if pr <= primal_tol and dr <= dual_tol and -1e-12 <= gap <= gap_tol:
                status = "converged"
                break
        if perf_counter() - start >= max_seconds:
            status = "time_budget"
            break
        # Compare each residual to its own fixed stopping scale. Original v1
        # compared residuals in incompatible scales for high-dynamic-range F.
        if it % 10 == 0:
            if pr / primal_tol > 2 * (dr / dual_tol):
                mu *= 2
            elif dr / dual_tol > 2 * (pr / primal_tol):
                mu /= 2
    low *= scale
    sparse *= scale
    if not np.isfinite(low).all() or not np.isfinite(sparse).all():
        raise FloatingPointError("nonfinite RPCA output")
    diag = dict(status=status, dual_relative=dr, relative_gap=gap)
    if return_dual:
        diag["dual_witness"] = _dual_witness(dual, lam)
    return sparse, low, diag
