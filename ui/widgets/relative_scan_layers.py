"""Bounded display meshes for the trajectory viewer's relative scan overlays.

Only display coordinates belong here. Z is a visual fraction of the canvas,
never an elevation, depth, or conversion of the samples to metres.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# One draw call per layer. Never keep the original line matrices in GL items.
_FENCE_BUDGET = 196_608
_SLICE_SIDE = 256


def _indices(size, count):
    return np.linspace(0, size - 1, min(size, count), dtype=np.intp)


def _faces(valid):
    """Omit incomplete cells instead of bridging holes with zero-valued pixels."""
    rows, cols = np.nonzero(valid[:-1, :-1] & valid[1:, :-1]
                            & valid[:-1, 1:] & valid[1:, 1:])
    width = valid.shape[1]
    start = (rows * width + cols).astype(np.uint32)
    return (start[:, None] + np.array([0, width, 1, 1, width, width + 1],
                                       dtype=np.uint32)).reshape(-1, 3)


@dataclass
class _Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray

    def data(self):
        return dict(vertexes=self.vertices, faces=self.faces, vertexColors=self.colors)


def _limit(values):
    return float(np.percentile(np.abs(values[np.isfinite(values)]), 98)) or 1.0


def _fences(lines, matrices, fractions, shared, alpha):
    """Sample only the shown pixels. Use the C-scan's normalized trace order."""
    if not lines or len(lines) * 4 > _FENCE_BUDGET:
        return None
    side = min(384, int((_FENCE_BUDGET // len(lines)) ** 0.5))
    vertices, faces, samples = [], [], []
    offset = 0
    for lid, xy in lines.items():
        matrix = matrices.get(lid)
        if matrix is None or matrix.ndim != 2 or min(matrix.shape) < 2 or len(xy) < 2:
            continue
        rows, cols = matrix.shape
        r, c = _indices(rows, side), _indices(cols, side)
        values = matrix[np.ix_(r, c)]
        triangles = _faces(np.isfinite(values))
        if not triangles.size:
            continue
        # Local XY is copied from the existing scene. No independent projection.
        u = c / (cols - 1)
        source = np.linspace(0, 1, len(xy))
        points = np.empty((*values.shape, 3), dtype=np.float32)
        for axis in (0, 1):
            points[:, :, axis] = np.interp(u, source, xy[:, axis])
        points[:, :, 2] = -fractions[lid] * r[:, None] / (rows - 1)
        vertices.append(points.reshape(-1, 3))
        faces.append(triangles + offset)
        samples.append(values.ravel().astype(np.float64, copy=False))
        offset += values.size
    if not samples:
        return None
    limit = _limit(np.concatenate(samples)) if shared else None
    signed = np.concatenate([np.clip(v / (limit or _limit(v)), -1, 1) for v in samples])
    # A symmetric, zero-centred blue/white/red scale for the original samples.
    signed[~np.isfinite(signed)] = 0
    colors = np.empty((offset, 4), dtype=np.float32)
    colors[:, 0] = 1 + np.minimum(signed, 0)
    colors[:, 1] = 1 - np.abs(signed)
    colors[:, 2] = 1 - np.maximum(signed, 0)
    colors[:, 3] = alpha
    return _Mesh(np.concatenate(vertices), np.concatenate(faces), colors)


def _slice(payload, origin, level, levels, lut):
    matrix = np.asarray(payload['matrix'])
    if matrix.ndim != 2 or min(matrix.shape) < 2 or levels is None:
        return None
    lo, hi = levels
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        return None
    r, c = (_indices(size, _SLICE_SIDE) for size in matrix.shape)
    values = matrix[np.ix_(r, c)]
    faces = _faces(np.isfinite(values))
    if not faces.size:
        return None
    cell = float(payload['cell_size_m'])
    points = np.empty((*values.shape, 3), dtype=np.float32)
    # Match DepthSliceView's pixel centres: row zero is the northern edge.
    points[:, :, 0] = float(payload['x_origin_m']) - origin[0] + c * cell
    points[:, :, 1] = float(payload['y_origin_m']) - origin[1] - r[:, None] * cell
    points[:, :, 2] = -level
    index = np.clip(np.nan_to_num((values.ravel() - lo) / (hi - lo)), 0, 1)
    colors = np.empty((values.size, 4), dtype=np.float32)
    colors[:, :3] = lut[(index * (len(lut) - 1)).astype(int), :3] / 255.0
    colors[:, 3] = 0.76
    return _Mesh(points.reshape(-1, 3), faces, colors)


class RelativeScanLayers:
    """Keep the two transient layers independent of terrain and camera state."""

    def __init__(self, view):
        self.view = view
        self.fence_item = self.slice_item = None
        self._fence_mesh = None
        self._shared = None

    def _replace(self, item, mesh, order):
        if mesh is None:
            if item is not None:
                self.view.removeItem(item)
            return None
        if item is None:
            from OpenGL.GL import GL_DEPTH_TEST
            from pyqtgraph.opengl import GLMeshItem
            from pyqtgraph.opengl.GLGraphicsItem import GLOptions

            # Explicitly rendered as an overlay so an opaque DEM cannot hide it.
            options = {**GLOptions['translucent'], GL_DEPTH_TEST: False}
            item = GLMeshItem(**mesh.data(), computeNormals=False, glOptions=options)
            item.setDepthValue(order)
            self.view.addItem(item)
        else:
            item.setMeshData(**mesh.data())
        return item

    def clear(self):
        self.clear_fences()
        self.clear_slice()

    def clear_fences(self):
        self.fence_item = self._replace(self.fence_item, None, 1)
        self._fence_mesh = None

    def clear_slice(self):
        self.slice_item = self._replace(self.slice_item, None, 2)

    def set_opacity(self, alpha):
        if self._fence_mesh is not None:
            self._fence_mesh.colors[:, 3] = alpha
            self.fence_item.setMeshData(**self._fence_mesh.data())

    def show_fences(self, tracks, matrices, fractions, origin, height, shared, alpha):
        if self.fence_item is not None and self._shared == shared:
            return
        lines = {lid: xyz[:, :2] - origin[:2] for lid, _, xyz in tracks if lid in matrices}
        self._shared = shared
        self._fence_mesh = _fences(lines, matrices, fractions, shared, alpha)
        self.fence_item = self._replace(self.fence_item, self._fence_mesh, 1)
        if self.fence_item is not None:
            self.fence_item.resetTransform()
            self.fence_item.scale(1, 1, height)

    def show_slice(self, payload, origin, height, level, levels, lut):
        mesh = _slice(payload, origin, level, levels, lut)
        self.slice_item = self._replace(self.slice_item, mesh, 2)
        if self.slice_item is not None:
            self.slice_item.resetTransform()
            self.slice_item.scale(1, 1, height)
