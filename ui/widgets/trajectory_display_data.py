"""Input adapters for the 3D trajectory widget, independent of Qt and GL state."""
from __future__ import annotations

import numpy as np

from ui.widgets.map_tiles import WORLD_SIZE_M, extract_epsg


def lonlat_xyz_to_mercator(xyz: np.ndarray) -> np.ndarray:
    """经纬度（度）xyz → Web Mercator（米）xyz，z 原样保留。"""
    out = np.array(xyz, dtype=float, copy=True)
    radius = WORLD_SIZE_M / (2.0 * np.pi)
    out[:, 0] = radius * np.radians(out[:, 0])
    lat = np.radians(np.clip(out[:, 1], -85.0, 85.0))
    out[:, 1] = radius * np.log(np.tan(np.pi / 4.0 + lat / 2.0))
    return out


def _point_ground_z(p) -> float:
    """单点地表高程估算：优先 metadata 的 ground_elevation_m，
    否则 轨迹海拔 − 离地高度（flight_height_m）；缺数据返回 NaN。"""
    ge = getattr(p, 'ground_elevation_m', None)
    if ge is not None and np.isfinite(ge):
        return float(ge)
    z = getattr(p, 'elevation_m', None)
    fh = getattr(p, 'flight_height_m', None)
    if z is None or fh is None:
        return float('nan')
    z = float(z)
    fh = float(fh)
    if not (np.isfinite(z) and np.isfinite(fh)):
        return float('nan')
    return z - fh


def display_track_arrays(tracks):
    """Collect the view's existing track arrays, display CRS and overlay eligibility."""
    arrays = []
    frames = set()
    complete = True
    epsg = None
    lonlat_like = True
    for track in tracks or []:
        points = list(getattr(track, 'points', ()) or ())
        if not points:
            complete = False
            continue
        xyz = np.asarray([[float(getattr(p, 'x', 0.0)),
                           float(getattr(p, 'y', 0.0)),
                           float(getattr(p, 'elevation_m', 0.0))]
                          for p in points], dtype=float)
        gxyz = np.asarray([[float(getattr(p, 'x', 0.0)),
                            float(getattr(p, 'y', 0.0)),
                            _point_ground_z(p)]
                           for p in points], dtype=float)
        finite = np.isfinite(xyz).all(axis=1)
        complete = complete and bool(finite.all())
        crs = str(getattr(track, 'coordinate_system', '') or '')
        frames.add(extract_epsg(crs) or crs)
        if np.count_nonzero(finite) < 1:
            continue
        arrays.append((str(getattr(track, 'line_id', '') or ''),
                       xyz[finite], gxyz[finite]))
        if np.nanmax(np.abs(xyz[:, :2])) >= 1000.0:
            lonlat_like = False
        if epsg is None:
            epsg = extract_epsg(getattr(track, 'coordinate_system', ''))
    # 坐标系启发：无 EPSG 且数值像经纬度 → 按 EPSG:4326
    if epsg is None and lonlat_like:
        epsg = 4326
    return arrays, epsg, complete and len(frames) == 1
