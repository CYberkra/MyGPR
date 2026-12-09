"""Full-resolution multiscale features and native-configuration consequence queries."""

import math

import torch
from torch import nn
from torch.nn import functional as F

import numpy as np


class ResidualUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + self.body(x)


class ScaleExchange(nn.Module):
    """Local, phase-aligned exchange; no full-image attention or normalization."""

    def __init__(self, widths):
        super().__init__()
        self.units = nn.ModuleList([ResidualUnit(c) for c in widths])
        self.projections = nn.ModuleDict(
            {f"{i}_{j}": nn.Conv2d(widths[j], widths[i], 1) for i in range(3) for j in range(3) if i != j}
        )

    def forward(self, features):
        values = [unit(value) for unit, value in zip(self.units, features)]
        outputs = []
        for i in range(3):
            sources = [values[i]]
            for j in range(3):
                if i == j:
                    continue
                z = values[j]
                if j < i:
                    z = F.avg_pool2d(z, 2 ** (i - j))
                z = self.projections[f"{i}_{j}"](z)
                if j > i:
                    z = F.interpolate(z, scale_factor=2 ** (j - i), mode="nearest")
                sources.append(z)
            outputs.append(F.silu(sum(sources) / math.sqrt(3)))
        return outputs


class FullResolutionConfigNetwork(nn.Module):
    """F-only image -> T,X,queries,costs. Native operators remain external.

    Three parallel spatial scales, two exchanges, full-resolution output. FiLM
    changes only internal features, never the native algorithm output strength.
    """

    halo = 32

    def __init__(self, in_channels=3):
        super().__init__()
        self.in_channels = int(in_channels)
        if self.in_channels < 3:
            raise ValueError("observation requires at least the three base channels")
        self.entry = nn.Conv2d(self.in_channels, 8, 3, padding=1)
        self.down1 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.exchanges = nn.ModuleList([ScaleExchange((8, 16, 32)) for _ in range(2)])
        self.merge = nn.Conv2d(8 + 16 + 32, 16, 1)
        self.film = nn.Linear(12, 32)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        # conditioned local, aperture context, edge fraction, global mean/max,
        # measured singular spectrum and actual native query descriptor.
        self.quality = nn.Sequential(nn.Linear(16 + 16 + 1 + 32 + 8 + 12, 32), nn.SiLU(), nn.Linear(32, 3))

    def encode(self, image):
        if image.ndim != 4 or image.shape[1] != self.in_channels:
            raise ValueError("require B,%d,time,position features" % self.in_channels)
        h, w = image.shape[-2:]
        image = F.pad(image, (0, (-w) % 4, 0, (-h) % 4), mode="replicate")
        high = F.silu(self.entry(image))
        middle = F.silu(self.down1(high))
        low = F.silu(self.down2(middle))
        values = [high, middle, low]
        for exchange in self.exchanges:
            values = exchange(values)
        merged = torch.cat(
            [
                values[0],
                F.interpolate(values[1], scale_factor=2, mode="nearest"),
                F.interpolate(values[2], scale_factor=4, mode="nearest"),
            ],
            1,
        )
        return F.silu(self.merge(merged))[..., :h, :w]

    def encode_tiled(self, image, tile_shape, check_cancel, *, out=None):
        h, w = image.shape[-2:]
        th, tw = tile_shape
        if min(th, tw) < 1:
            raise ValueError("positive tile shape required")
        padded = F.pad(image, (0, (-w) % 4, 0, (-h) % 4), mode="replicate")
        hp, wp = padded.shape[-2:]
        for t0 in range(0, h, th):
            t1 = min(t0 + th, h)
            for x0 in range(0, w, tw):
                check_cancel()
                x1 = min(x0 + tw, w)
                a = max(0, ((t0 - self.halo) // 4) * 4)
                b = min(hp, ((t1 + self.halo + 3) // 4) * 4)
                c = max(0, ((x0 - self.halo) // 4) * 4)
                d = min(wp, ((x1 + self.halo + 3) // 4) * 4)
                value = self.encode(padded[..., a:b, c:d])
                if out is None:
                    out = value.new_empty((*value.shape[:2], h, w))
                out[..., t0:t1, x0:x1] = value[..., t0 - a : t1 - a, x0 - c : x1 - c]
        return out

    @staticmethod
    def global_context(encoded, spectrum):
        return torch.cat((encoded.mean((-1, -2)), encoded.amax((-1, -2)), spectrum), -1)

    def query_region(
        self, encoded, spectrum, codes, radii, *,
        t_slice=None, x_slice=None, coordinates=None, context_summary=None,
    ):
        b, c, h, w = encoded.shape
        if coordinates is None:
            t_slice = slice(0, h) if t_slice is None else t_slice
            x_slice = slice(0, w) if x_slice is None else x_slice
            centers = torch.arange(x_slice.start, x_slice.stop, device=encoded.device)
            rows = encoded[:, :, t_slice]
            local = rows[:, :, :, x_slice]
        else:
            time_ids, centers = coordinates
            rows = encoded.index_select(-2, time_ids)
            local = rows.index_select(-1, centers)
        local = local.permute(0, 2, 3, 1)
        global_context = self.global_context(encoded, spectrum) if context_summary is None else context_summary
        global_context = global_context[:, None, None].expand(-1, local.shape[1], local.shape[2], -1)
        prefix = F.pad(rows.cumsum(-1), (1, 0))
        spatial_mean = rows.mean(-1, keepdim=True)
        outputs = []
        for code, radius in zip(codes, radii):
            if radius < 0:
                context = spatial_mean.expand(-1, -1, -1, local.shape[2])
                fraction = torch.ones_like(context[:, :1])
            else:
                r = int(radius)
                lo, hi = (centers - r).clamp_min(0), (centers + r + 1).clamp_max(w)
                count = hi - lo
                context = (prefix[..., hi] - prefix[..., lo]) / count
                fraction = count[None, None, None].expand(b, 1, local.shape[1], -1) / (2 * r + 1)
            gamma, beta = self.film(code).chunk(2)
            modulated = local * (1 + gamma) + beta
            action = code[None, None, None].expand(b, local.shape[1], local.shape[2], -1)
            joined = torch.cat(
                (modulated, context.permute(0, 2, 3, 1), fraction.permute(0, 2, 3, 1), global_context, action), -1
            )
            outputs.append(F.softplus(self.quality(joined)))
        return torch.stack(outputs, -2)


def query_radii(actions, view, apertures):
    """Only native moving-mean support varies; full native fits retain full scope."""
    return np.array(
        [
            max(1, int(round(s / (2 * view["grid_dx_m"])))) if a.startswith("local_w") else -1
            for a, s in zip(actions, apertures)
        ],
        np.int64,
    )
