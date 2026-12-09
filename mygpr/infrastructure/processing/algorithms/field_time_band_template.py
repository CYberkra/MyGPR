"""Engineering half-space template used only in forced time-band replay."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.special import hankel1

from .field_time_band_constants import BASELINE_M, C_M_PER_NS, F0_GHZ

EPS0 = 8.8541878128e-12
EPS_GRID = np.arange(5., 10.)
LAG_NS = np.arange(-8, 9) * .05
CONDUCTIVITY_S_M = .003


def _source_grid(t):
    dt = float(np.median(np.diff(t)))
    n = next_fast_len(8 * t.size)
    freq = rfftfreq(n, dt)
    selected = (freq > 0) & (freq < 3.2 * F0_GHZ)
    freq = freq[selected]
    q = np.pi * F0_GHZ * (np.arange(n) * dt + dt / 2 - np.sqrt(2) / F0_GHZ)
    source = (1 - 2 * q * q) * np.exp(-q * q)
    blend = np.clip((3.2 - freq / F0_GHZ) / .4, 0., 1.)
    taper = .5 * (1 - np.cos(np.pi * blend))
    current = -1j * 2 * np.pi * freq * rfft(source)[selected] * taper
    return n, selected, freq, current


def _height_bank(freq, height, check_cancel):
    nodes, weights = leggauss(256)
    theta, theta_weights = (nodes + 1) * np.pi / 4, weights * np.pi / 4
    u, u_weights = (nodes + 1) * 4, weights * 4
    sine, cosine, sinh, cosh = np.sin(theta), np.cos(theta), np.sinh(u), np.cosh(u)
    reflection = np.empty((len(height), len(freq), len(EPS_GRID)), complex)
    for start in range(0, len(freq), 16):
        check_cancel()
        block = slice(start, start + 16)
        f = freq[block, None, None]
        k = 2 * np.pi * f / C_M_PER_NS
        lossy = EPS_GRID + 1j * CONDUCTIVITY_S_M / (2 * np.pi * f * 1e9 * EPS0)
        prop_root = np.sqrt(lossy - sine[None, :, None] ** 2)
        evan_root = np.sqrt(lossy - cosh[None, :, None] ** 2)
        prop = (cosine[None, :, None] - prop_root) / (cosine[None, :, None] + prop_root)
        evan = (1j * sinh[None, :, None] - evan_root) / (1j * sinh[None, :, None] + evan_root)
        prop *= np.cos(k * BASELINE_M * sine[None, :, None]) * theta_weights[None, :, None]
        evan *= np.cos(k * BASELINE_M * cosh[None, :, None]) * u_weights[None, :, None]
        two_h = 2 * height[None, :, None]
        a = np.exp(1j * k * two_h * cosine) @ prop
        b = np.exp(-k * two_h * sinh) @ evan
        reflection[:, block, :] = ((1j * a + b) / (2 * np.pi)).transpose(1, 0, 2)
    return reflection


def _height_groups(height):
    nodes = (1 - np.cos(np.pi * np.arange(21) / 20)) / 2
    sign = (-1.) ** np.arange(21)
    sign[[0, -1]] *= .5
    floors = np.floor(height).astype(int)
    for floor in np.unique(floors):
        columns = np.flatnonzero(floors == floor)
        grid = floor + nodes
        delta = height[columns, None] - grid
        exact = delta == 0
        weights = sign[None, :] / np.where(exact, 1., delta)
        weights[exact.any(1)] = exact[exact.any(1)]
        weights /= weights.sum(1)[:, None]
        yield columns, grid, weights


def fit_template(field, t_ns, height, check_cancel):
    n, selected, freq, current = _source_grid(t_ns)
    early = (t_ns >= 0) & (t_ns <= 5)
    target = field[early].T
    power = np.square(target).sum()
    if not len(freq) or early.sum() < 2 or power <= 0:
        raise ValueError("强制首选需要 0–5 ns 内含有有效波形的早时窗")
    direct = np.conj(1j / 4 * hankel1(0, 2 * np.pi * freq * BASELINE_M / C_M_PER_NS)) * current
    clock = np.exp(2j * np.pi * freq[:, None, None] * (t_ns[early][None, None, :] - LAG_NS[None, :, None]))
    if n % 2 == 0 and selected[-1]:
        clock[-1] *= .5
    dot = np.zeros((len(EPS_GRID), len(LAG_NS)))
    energy = np.zeros_like(dot)
    groups = []
    for columns, grid, weights in _height_groups(height):
        bank = direct[None, :, None] + np.conj(_height_bank(freq, grid, check_cancel)) * current[None, :, None]
        initial = (2 / n) * (bank.transpose(0, 2, 1) @ clock.reshape(len(freq), -1)).real
        for start in range(0, len(columns), 64):
            sl = slice(start, start + 64)
            pre = (weights[sl] @ initial.reshape(len(grid), -1)).reshape(-1, *dot.shape, early.sum())
            dot += np.einsum("helt,ht->el", pre, target[columns[sl]])
            energy += np.einsum("helt,helt->el", pre, pre)
        groups.append((columns, weights, bank))
    explained = np.divide(dot ** 2, energy, out=np.full_like(energy, -np.inf), where=energy > 0)
    i, j = np.unravel_index(explained.argmax(), explained.shape)
    if not np.isfinite(explained[i, j]):
        raise ValueError("强制首选的半空间模板在早时窗不可拟合")
    gain = dot[i, j] / energy[i, j]
    lag = LAG_NS[j]
    phase = np.exp(-2j * np.pi * freq * lag)
    template = np.empty_like(field)
    for columns, weights, bank in groups:
        for start in range(0, len(columns), 64):
            check_cancel()
            sl = slice(start, start + 64)
            values = np.zeros((n // 2 + 1, len(columns[sl])), complex)
            values[selected] = (weights[sl] @ bank[:, :, i]).T * phase[:, None]
            template[:, columns[sl]] = gain * irfft(values, n=n, axis=0)[:len(t_ns)]
    return template, {
        "fit_samples_per_trace": int(early.sum()),
        "fit_relative_rms": float(np.linalg.norm(template[early].T - target) / np.sqrt(power)),
        "proxy_relative_permittivity": float(EPS_GRID[i]),
        "proxy_gain": float(gain),
        "proxy_delay_ns": float(lag),
        "proxy_conductivity_s_m": CONDUCTIVITY_S_M,
    }
