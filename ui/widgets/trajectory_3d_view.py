# -*- coding: utf-8 -*-
"""Trajectory3DView — 三维测线轨迹视图（可叠加真实地形 + 卫星影像贴图）。

pyqtgraph.opengl.GLViewWidget：GLGridItem 地面网格 + 每条测线一条
GLLinePlotItem（颜色与平面地图一致）。EPSG:4326（经纬度）轨迹先转
Web Mercator 米再显示——否则 xy（度，跨度 ~0.01）与 z（米，百米级）
尺度悬殊，测线会塌缩成一根竖线。坐标归一化到局部原点（全体点减均值），
z 取 elevation_m。import pyqtgraph.opengl 失败（缺 PyOpenGL）时降级为
QLabel 提示，不影响页面其余部分。

真实地形三种来源（set_terrain_source）：在线下载（测线坐标系可识别时，
后台线程按测线包围盒下载 AWS Terrarium 高程瓦片，磁盘缓存
``ui.desktop_backend_facade.tile_cache_dir()/terrarium/``）、本地 DEM 格网、测线数据估算
（地面散点 = 轨迹海拔 − 离地高度，线性三角剖分插值成网格，免高程瓦片下载）。
解码拼接后重采样到测线坐标系规则网格，以 GLSurfacePlotItem
（自定义顶光 shader + 逐顶点色）铺地；网络失败静默降级为平面网格。
影像贴图：同一后台任务再按 GCJ-02 全局像素坐标逐顶点采样高德影像
（与 2D 地图共用磁盘缓存），有效顶点覆盖色表；不可用则退回
gist_earth 陆地段色表。显示模式（均不动原始数据）：
- 垂直夸张 set_vertical_exaggeration（关于 DEM 均值缩放 z）
- 测线贴地 set_track_drape（测线高程改从 DEM 采样 +抬升 max(范围*5%, 2m)）
- 影像贴图 set_imagery_enabled（影像 ↔ 高程色表）
瓦片解码 / 采样数学均为 ui.widgets.terrain_tiles 中的纯函数。
"""
from __future__ import annotations
from ui import constants

import logging
import io
import os
from threading import Event
import urllib.request

import numpy as np
from PIL import Image
from PyQt6.QtCore import QObject, QRunnable, Qt, QThreadPool, pyqtSignal
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import isDarkTheme

from ui.desktop_backend_facade import tile_cache_dir
from ui.widgets.context_menus import add_action, bind_menu_keys, make_menu, show_menu
from ui.widgets.empty_state import EmptyStateOverlay
from ui.widgets.local_dem import dem_covers_bbox
from ui.widgets.map_tiles import (TILE_SOURCE_MAX_ZOOM, WORLD_SIZE_M,
                                  extract_epsg, lonlat_to_tile, tile_url,
                                  unique_tmp_path, wgs84_to_gcj02,
                                  zoom_for_resolution)
from ui.widgets.terrain_tiles import (decode_terrarium, interpolate_scatter,
                                      mosaic_from_tiles,
                                      sample_bilinear, sample_imagery_pixels,
                                      terrarium_cache_path,
                                      terrarium_url, tile_grid_for_bbox)

_GL_STATE: dict = {}


def _gl_state() -> tuple:
    """惰性导入 pyqtgraph.opengl，返回 (gl 模块, QVector3D)；失败为 (None, None)。

    原先的模块级 try-import 会在**导入本模块时**就拉起 pyqtgraph.opengl
    （含 PyOpenGL / OpenGL 绑定，实测 ~360 ms），而本模块由空间信息页顶层引入，
    于是每个用户开局都要为"可能永远不打开的三维分段"付费。改为首次真正需要
    GL 时才导入，结果缓存在 _GL_STATE，重复调用零成本。

    降级语义与原先完全一致：PyOpenGL 缺失或任何导入失败 → (None, None)，
    由调用方走 fallback（QLabel 提示 / 直接返回不渲染）。
    """
    if not _GL_STATE:
        try:
            import pyqtgraph.opengl as gl
            from PyQt6.QtGui import QVector3D as vector
        except Exception:  # noqa: BLE001 - PyOpenGL 缺失等任意导入失败 → 降级
            gl, vector = None, None
        _GL_STATE['gl'], _GL_STATE['vec'] = gl, vector
    return _GL_STATE['gl'], _GL_STATE['vec']

_LOGGER = logging.getLogger(__name__)

_TERRAIN_CACHE_ROOT = tile_cache_dir()
_USER_AGENT = 'MyGPR/1.0 (https://mygpr.local; terrain client)'
_TERRAIN_GRID = 224              # 地形网格每边采样数（兼顾高清影像与 60fps 旋转）


def _smooth_terrain_elevation(z: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Smooth coarse online DEM upsampling facets while preserving finite bounds."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2 or arr.size < 9 or sigma <= 0.0:
        return arr.astype(np.float32)
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(arr, sigma=float(sigma), mode='nearest').astype(np.float32)
    except Exception:
        return arr.astype(np.float32)


def _compute_hillshade(z: np.ndarray, dx: float, dy: float,
                       azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    """Pure-NumPy directional hillshade in [0, 1] for crisp 3D terrain relief."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return np.ones(arr.shape, dtype=np.float32)
    step_x = max(abs(float(dx)), 1e-3)
    step_y = max(abs(float(dy)), 1e-3)
    dz_dy, dz_dx = np.gradient(arr, step_y, step_x)
    slope = np.arctan(np.hypot(dz_dx, dz_dy))
    aspect = np.arctan2(-dz_dx, dz_dy)
    az = np.deg2rad(azimuth_deg)
    alt = np.deg2rad(altitude_deg)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(shade, 0.0, 1.0).astype(np.float32)


def _diverging_rgba(norm: np.ndarray, opacity: float) -> np.ndarray:
    """Map normalized values in [-1, 1] to seismic blue-white-red RGBA (float32)."""
    n = np.clip(np.asarray(norm, dtype=np.float32), -1.0, 1.0)
    rgba = np.empty(n.shape + (4,), dtype=np.float32)
    neg = np.clip(-n, 0.0, 1.0)
    pos = np.clip(n, 0.0, 1.0)
    rgba[..., 0] = 0.96 - 0.78 * neg + 0.02 * pos
    rgba[..., 1] = 0.96 - 0.56 * neg - 0.72 * pos
    rgba[..., 2] = 0.96 - 0.06 * neg - 0.78 * pos
    rgba[..., 3] = np.where(np.isfinite(norm), float(np.clip(opacity, 0.05, 1.0)), 0.0)
    return rgba


def _sequential_rgba(norm: np.ndarray, opacity: float) -> np.ndarray:
    """Map normalized values in [0, 1] to warm sequential RGBA (float32)."""
    n = np.clip(np.asarray(norm, dtype=np.float32), 0.0, 1.0)
    rgba = np.empty(n.shape + (4,), dtype=np.float32)
    rgba[..., 0] = np.clip(0.16 + 0.82 * (n ** 0.8), 0.0, 1.0)
    rgba[..., 1] = np.clip(0.22 + 0.66 * np.sin(n * np.pi * 0.82), 0.0, 1.0)
    rgba[..., 2] = np.clip(0.46 - 0.34 * n, 0.0, 1.0)
    rgba[..., 3] = np.where(np.isfinite(norm), float(np.clip(opacity, 0.05, 1.0)), 0.0)
    return rgba


def build_bscan_fence_mesh(
    track_xyz: np.ndarray,
    matrix: np.ndarray,
    depth_m: float,
    *,
    origin: np.ndarray,
    exag: float = 1.0,
    opacity: float = 0.88,
    max_traces: int = 160,
    max_samples: int = 96,
    vmax: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build a vertical 3D B-scan fence mesh (vertices, faces, vertex_colors) under a track."""
    pts = np.asarray(track_xyz, dtype=np.float64)
    mat = np.asarray(matrix, dtype=np.float32)
    depth = float(depth_m)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 3:
        return None
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2 or not np.isfinite(depth) or depth <= 0.0:
        return None

    n_samp, n_tr = mat.shape
    nz = max(2, min(n_samp, int(max_samples)))
    nx = max(2, min(n_tr, int(max_traces)))
    row_idx = np.linspace(0, n_samp - 1, nz).round().astype(np.int64)
    col_idx = np.linspace(0, n_tr - 1, nx).round().astype(np.int64)
    sub = mat[np.ix_(row_idx, col_idx)]

    t_src = np.linspace(0.0, 1.0, pts.shape[0])
    t_dst = np.linspace(0.0, 1.0, nx)
    tx = np.interp(t_dst, t_src, pts[:, 0]) - float(origin[0])
    ty = np.interp(t_dst, t_src, pts[:, 1]) - float(origin[1])
    tz_top = np.interp(t_dst, t_src, pts[:, 2]) - float(origin[2])
    z_offsets = np.linspace(0.0, depth * max(0.1, float(exag)), nz, dtype=np.float64)

    vx = np.broadcast_to(tx[None, :], (nz, nx))
    vy = np.broadcast_to(ty[None, :], (nz, nx))
    vz = tz_top[None, :] - z_offsets[:, None]
    vertices = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3).astype(np.float32)

    r = np.arange(nz - 1, dtype=np.int32)[:, None]
    c = np.arange(nx - 1, dtype=np.int32)[None, :]
    v00 = (r * nx + c).ravel()
    v01 = v00 + 1
    v10 = v00 + nx
    v11 = v10 + 1
    faces = np.empty((v00.size * 2, 3), dtype=np.int32)
    faces[0::2] = np.column_stack([v00, v10, v01])
    faces[1::2] = np.column_stack([v01, v10, v11])

    finite = sub[np.isfinite(sub)]
    scale = float(vmax) if (vmax is not None and np.isfinite(vmax) and vmax > 0.0) else (
        float(np.percentile(np.abs(finite), 98)) if finite.size else 1.0
    )
    scale = max(scale, 1e-6)
    colors = _diverging_rgba(sub / scale, opacity).reshape(-1, 4)
    return vertices, faces, colors


def build_horizontal_slice_mesh(
    payload: dict,
    z_elevation_m: float,
    *,
    origin: np.ndarray,
    exag: float = 1.0,
    opacity: float = 0.72,
    max_dim: int = 128,
    epsg: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build a horizontal 3D C-Scan slice mesh (vertices, faces, vertex_colors) from a grid payload."""
    if not isinstance(payload, dict) or 'matrix' not in payload:
        return None
    mat = np.asarray(payload['matrix'], dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        return None
    cell = float(payload.get('cell_size_m', 0.0) or 0.0)
    if not np.isfinite(cell) or cell <= 0.0:
        return None
    x0 = float(payload.get('x_origin_m', 0.0))
    y0 = float(payload.get('y_origin_m', 0.0))

    nrows, ncols = mat.shape
    nr = max(2, min(nrows, int(max_dim)))
    nc = max(2, min(ncols, int(max_dim)))
    r_idx = np.linspace(0, nrows - 1, nr).round().astype(np.int64)
    c_idx = np.linspace(0, ncols - 1, nc).round().astype(np.int64)
    sub = mat[np.ix_(r_idx, c_idx)]

    xs = x0 + c_idx.astype(np.float64) * cell
    ys = y0 - r_idx.astype(np.float64) * cell
    gx, gy = np.meshgrid(xs, ys)
    if epsg == 4326:
        pts_m = _lonlat_xyz_to_mercator(
            np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)])
        )
        gx = pts_m[:, 0].reshape(nr, nc)
        gy = pts_m[:, 1].reshape(nr, nc)

    z_local = (float(z_elevation_m) - float(origin[2])) * max(0.1, float(exag))
    vx = gx - float(origin[0])
    vy = gy - float(origin[1])
    vz = np.full((nr, nc), z_local, dtype=np.float64)
    vertices = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3).astype(np.float32)

    valid = np.isfinite(sub)
    quad_ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    rr, cc = np.nonzero(quad_ok)
    if rr.size == 0:
        return None
    v00 = (rr * nc + cc).astype(np.int32)
    v01 = v00 + 1
    v10 = v00 + nc
    v11 = v10 + 1
    faces = np.empty((v00.size * 2, 3), dtype=np.int32)
    faces[0::2] = np.column_stack([v00, v10, v01])
    faces[1::2] = np.column_stack([v01, v10, v11])

    finite_vals = sub[valid]
    vmin = float(payload.get('vmin')) if payload.get('vmin') is not None else float(np.percentile(finite_vals, 2))
    vmax = float(payload.get('vmax')) if payload.get('vmax') is not None else float(np.percentile(finite_vals, 98))
    span = max(vmax - vmin, 1e-6)
    norm = (sub - vmin) / span
    colors = _sequential_rgba(norm, opacity).reshape(-1, 4)
    return vertices, faces, colors


def _lonlat_xyz_to_mercator(xyz: np.ndarray) -> np.ndarray:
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


_TERRAIN_CMAP = None


def _terrain_cmap():
    """gist_earth 地形色表（绿谷→棕山→白雪顶），惰性构建。"""
    global _TERRAIN_CMAP
    if _TERRAIN_CMAP is None:
        import pyqtgraph as pg
        _TERRAIN_CMAP = pg.colormap.getFromMatplotlib('gist_earth')
    return _TERRAIN_CMAP


_TERRAIN_SHADER = 'mygprTerrain'


def _register_terrain_shader() -> None:
    """注册自定义地形着色器（幂等）。

    pyqtgraph 内置 'shaded' 的光照方向为 (1,-1,-1)，朝上的地表
    dot(normal, light) 恒为负 → 只剩 0.2 环境光，地形渲成近全黑。
    这里改为顶光 (0.35,-0.35,0.87) + abs() 双面受光 + 0.45 环境光。
    """
    from pyqtgraph.opengl import shaders
    if _TERRAIN_SHADER in shaders.ShaderProgram.names:
        return
    shaders.ShaderProgram(_TERRAIN_SHADER, [
        shaders.VertexShader("""
            uniform mat4 u_mvp;
            uniform mat3 u_normal;
            attribute vec4 a_position;
            attribute vec3 a_normal;
            attribute vec4 a_color;
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                v_normal = normalize(u_normal * a_normal);
                v_color = a_color;
                gl_Position = u_mvp * a_position;
            }
        """),
        shaders.FragmentShader("""
            #ifdef GL_ES
            precision mediump float;
            #endif
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                vec3 n = normalize(v_normal);
                float p = abs(dot(n, normalize(vec3(0.35, -0.35, 0.87))));
                vec3 rgb = v_color.rgb * (0.55 + 0.45 * p);
                gl_FragColor = vec4(rgb, v_color.a);
            }
        """)])


class _TerrainSignals(QObject):
    """QRunnable 无法自带信号，用独立 QObject 回主线程。"""

    finished = pyqtSignal(int, object)   # generation, payload(dict|None)
    notice = pyqtSignal(str)             # 用户可见的构建提示（成功/降级原因）


class _TerrainWorker(QRunnable):
    """后台地形构建：下载高程瓦片 → 马赛克 → 双线性重采样。

    只做 urllib 下载与 numpy 运算——pyproj/PROJ 坐标换算全部在 GUI
    线程由 ``_prepare_terrain`` 预先完成。PROJ C 库在工作线程内创建
    Transformer 会在 proj.dll 段错误（native-crash.log 实证），即使
    Python 层加锁串行化也无法避免，因此工作线程完全不碰 pyproj。
    """

    def __init__(self, generation: int, prep: dict,
                 cache_root: str, signals: _TerrainSignals,
                 cancel_requested: Event | None = None) -> None:
        super().__init__()
        self._generation = int(generation)
        self._prep = prep            # _prepare_terrain 的预计算结果
        self._cache_root = cache_root
        self._signals = signals
        self._cancel_requested = cancel_requested if cancel_requested is not None else Event()

    def _fetch_tiles(self, zoom, bounds, fetch):
        x0, x1, y0, y1 = bounds
        tiles = {}
        for tx in range(x0, x1 + 1):
            for ty in range(y0, y1 + 1):
                if self._cancel_requested.is_set():
                    return None
                block = fetch(zoom, tx, ty)
                if self._cancel_requested.is_set():
                    return None
                if block is not None:
                    tiles[(tx, ty)] = block
        return tiles

    def _notice(self, message: str) -> None:
        if not self._cancel_requested.is_set():
            self._signals.notice.emit(message)

    def _fetch_tile(self, z: int, x: int, y: int) -> np.ndarray | None:
        if self._cancel_requested.is_set():
            return None
        path = terrarium_cache_path(self._cache_root, z, x, y)
        try:
            if not os.path.exists(path):
                request = urllib.request.Request(
                    terrarium_url(z, x, y), headers={'User-Agent': _USER_AGENT})
                with urllib.request.urlopen(request, timeout=15) as response:
                    if getattr(response, 'status', 200) != 200:
                        raise OSError(f'HTTP {response.status}')
                    data = response.read()
                if self._cancel_requested.is_set():
                    return None
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp_path = unique_tmp_path(path)
                with open(tmp_path, 'wb') as fh:
                    fh.write(data)
                os.replace(tmp_path, path)
            with open(path, 'rb') as fh:
                data = fh.read()
            return None if self._cancel_requested.is_set() else decode_terrarium(data)
        except Exception as exc:  # noqa: BLE001 - 离线/超时静默
            _LOGGER.debug('高程瓦片获取失败 %s/%s/%s: %s', z, x, y, exc)
            return None

    def _fetch_imagery_tile(self, z: int, x: int, y: int) -> np.ndarray | None:
        """高德影像瓦片 → (256,256,3) uint8（与 2D 地图共用磁盘缓存目录）。"""
        if self._cancel_requested.is_set():
            return None
        path = os.path.join(self._cache_root, 'gaode_img',
                            str(z), str(x), f'{y}.png')
        try:
            if not os.path.exists(path):
                request = urllib.request.Request(
                    tile_url('gaode_img', z, x, y),
                    headers={'User-Agent': _USER_AGENT})
                with urllib.request.urlopen(request, timeout=15) as response:
                    if getattr(response, 'status', 200) != 200:
                        raise OSError(f'HTTP {response.status}')
                    data = response.read()
                if self._cancel_requested.is_set():
                    return None
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp_path = unique_tmp_path(path)
                with open(tmp_path, 'wb') as fh:
                    fh.write(data)
                os.replace(tmp_path, path)
            with open(path, 'rb') as fh:
                data = fh.read()
            if self._cancel_requested.is_set():
                return None
            image = Image.open(io.BytesIO(data)).convert('RGB')
            if image.size != (256, 256):
                image = image.resize((256, 256))
            return np.asarray(image, dtype=np.uint8)
        except Exception as exc:  # noqa: BLE001 - 离线/超时静默，退回色表着色
            _LOGGER.debug('影像瓦片获取失败 %s/%s/%s: %s', z, x, y, exc)
            return None

    def run(self) -> None:
        if self._cancel_requested.is_set():
            return
        payload = None
        try:
            prep = self._prep
            local = prep.get('local_dem')
            estimate = prep.get('estimate')
            if local is not None:
                # 本地 DEM：免下载，直接在 Mercator 轴上双线性采样
                z = sample_bilinear(local['elev'], local['mx'], local['my'],
                                    prep['mx'], prep['my'])
                z = z.reshape(prep['shape'])
                if np.isfinite(z).any():
                    mean = float(np.nanmean(z))
                    z = np.where(np.isfinite(z), z, np.float32(mean))
                    payload = {'gx': prep['gx'], 'gy': prep['gy'],
                               'z': z.astype(np.float32)}
            elif estimate is not None:
                # 测线数据估算：散点（轨迹海拔−离地高度）线性三角剖分
                # 插值到显示网格（共线单测线等退化分布自动回退 IDW）
                z = interpolate_scatter(estimate['px'], estimate['py'],
                                        estimate['pz'],
                                        estimate['qx'], estimate['qy'])
                payload = {'gx': prep['gx'], 'gy': prep['gy'],
                           'z': z.reshape(prep['shape']).astype(np.float32),
                           # 估算地形与测线同源（z − 离地高度），无基准差，
                           # 跳过基准对齐以保留真实离地间距
                           'datum_align': False}
            else:
                zoom = prep['zoom']
                x0, x1, y0, y1 = prep['tile_range']
                requested = (x1 - x0 + 1) * (y1 - y0 + 1)
                tiles = self._fetch_tiles(zoom, (x0, x1, y0, y1), self._fetch_tile)
                if tiles is None:
                    return
                if not tiles:
                    self._notice(
                        '在线高程瓦片下载失败（网络不可达或超时），'
                        '已回退为平面网格；检查网络后可在右键菜单切换地形来源')
                elif len(tiles) < requested:
                    self._notice(
                        f'在线高程瓦片部分下载失败（{len(tiles)}/{requested}），'
                        '未覆盖区域地形将被填平')
                else:
                    self._notice('')
                if tiles:
                    elev, xs_m, ys_m = mosaic_from_tiles(tiles, zoom, x0, x1, y0, y1)
                    # 预计算的 Mercator 采样点 → 双线性采样 → 源坐标系规则网格
                    z = sample_bilinear(elev, xs_m, ys_m, prep['mx'], prep['my'])
                    z = z.reshape(prep['shape'])
                    if np.isfinite(z).any():
                        mean = float(np.nanmean(z))
                        z = np.where(np.isfinite(z), z, np.float32(mean))
                        z = _smooth_terrain_elevation(z, sigma=1.6)
                        payload = {'gx': prep['gx'], 'gy': prep['gy'],
                                   'z': z.astype(np.float32)}
            if payload is not None:
                # 影像贴图：按 GCJ-02 全局像素坐标逐顶点采样高德影像
                img_plan = prep.get('imagery')
                if img_plan:
                    izoom = img_plan['zoom']
                    ix0, ix1, iy0, iy1 = img_plan['tile_range']
                    itiles = self._fetch_tiles(izoom, (ix0, ix1, iy0, iy1), self._fetch_imagery_tile)
                    if itiles is None:
                        return
                    rgb = sample_imagery_pixels(
                        itiles, ix0, iy0, ix1, iy1,
                        img_plan['qpx'], img_plan['qpy'])
                    if rgb is not None and np.isfinite(rgb).any():
                        payload['imagery'] = rgb.reshape(
                            prep['shape'] + (3,)).astype(np.float32)
                        # Keep the texture and the geometrical mesh independent.
                        from ui.widgets.textured_surface import build_image_atlas
                        try:
                            textured = build_image_atlas(
                                itiles, (ix0, ix1, iy0, iy1), img_plan['qpx'],
                                img_plan['qpy'], prep['shape'])
                            if textured is not None:
                                payload['image_atlas'], payload['image_uv'] = textured
                        except Exception as exc:
                            _LOGGER.warning('影像纹理构建失败，保留逐顶点着色: %s', exc)
        except Exception as exc:  # noqa: BLE001 - 降级平面网格并提示
            _LOGGER.debug('地形构建失败: %s', exc)
            payload = None
            if (not self._cancel_requested.is_set() and self._prep.get('local_dem') is None
                    and self._prep.get('estimate') is None):
                self._notice(
                    f'在线地形构建失败（{exc}），已回退为平面网格')
        if not self._cancel_requested.is_set():
            self._signals.finished.emit(self._generation, payload)


class Trajectory3DView(QWidget):
    """三维轨迹视图容器（内部按需创建 GLViewWidget 或降级 QLabel）。"""

    # 本地 DEM 覆盖提示：'' = 正常/已清除；非空 = 警告文本（GUI 线程发出）
    local_dem_notice = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._gl_view = None           # 惰性创建：首次需要 3D 内容时才建（见 _ensure_gl_view）
        self._grid = None
        self._line_items: list = []
        self._fence_items: list = []
        self._fence_specs: dict[str, dict] = {}
        self._fence_visible: bool = True
        self._fence_opacity: float = 0.88
        self._slice_item = None
        self._slice_spec: dict | None = None
        self._slice_visible: bool = True
        self._terrain_item = None
        self._fallback_label = None
        self._terrain_pool = None
        self._terrain_signals = None
        self._terrain_generation = 0
        self._terrain_cancel = Event()
        self._terrain_shutdown = False
        self._origin = None
        self._extent = 1.0   # set_tracks 记录的数据范围（重置视角用）
        self._track_data: list = []      # (line_id, 颜色, xyz 显示坐标系绝对坐标)
        self._terrain_payload = None     # 最近一次地形 payload（重建场景用）
        self._exag = 1.0                 # 垂直夸张系数（仅显示）
        self._drape = False              # 测线贴地（高程从 DEM 采样）
        self._imagery_on = True          # 地形影像贴图（关 = 高程色表）
        self._local_dem = None           # 本地 DEM {'elev','lons','lats'}（优先于在线瓦片）
        self._terrain_src = None         # (epsg, terrain_bbox) 供本地 DEM 变更后重建地形
        self._terrain_source = 'online'  # 地形来源：online / local_dem / estimated
        self._ground_points = None       # 测线估算地面散点 (n,3) 显示坐标，z=地表高程
        # 主题缓存：GL 未建时先记住，惰性创建时应用。构造期按**当前主题**
        # 取初值——惰性预热的页面在窗口 _init_state 之后才构建，拿不到那次
        # 全量 apply_theme 遍历，写死 False 会让三维视图在深色下留白底。
        self._theme_dark = bool(isDarkTheme())
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._menu_shortcuts = bind_menu_keys(self, self._show_context_menu)
        # 空态引导浮层：无测线时覆盖容器，set_tracks 有数据即隐藏。
        # 先于 GL 视图创建（惰性），故 host = self；位于降级 QLabel 之上。
        self._empty_overlay = EmptyStateOverlay(
            self, icon=FIF.GLOBE, title='暂无三维轨迹',
            hint='勾选带定位信息的测线后，此处显示三维航迹与地形')
        # 注意：此处**不再**探测 pyqtgraph.opengl。降级提示改为惰性创建
        # （见 _ensure_fallback_label），否则惰性导入白做——__init__ 就会立刻付费。

    def _ensure_fallback_label(self) -> None:
        """无 PyOpenGL 时的降级提示；惰性创建，只在首次需要 GL 且不可用才建。"""
        if self._fallback_label is not None:
            return
        self._fallback_label = QLabel('三维视图需要 PyOpenGL', self)
        self._fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout().addWidget(self._fallback_label, 1)
        # 降级提示已是明确文案，空态浮层退场，避免两条提示叠字
        self._empty_overlay.setVisible(False)
        self._fallback_label.raise_()

    def _ensure_gl_view(self) -> bool:
        """首次需要显示 3D 内容时创建 GLViewWidget 与地形线程池。

        惰性创建避免为从不打开三维分段的用户支付 GL 上下文构建成本；
        GL 未建期间的语义值（主题/夸张/贴地/影像/地形来源/DEM）均已
        缓存在实例字段，创建后由首个 set_tracks 统一生效。
        返回 False = 无 PyOpenGL（降级路径）。
        """
        if self._terrain_shutdown:
            return False
        if self._gl_view is not None:
            return True
        gl, _ = _gl_state()
        if gl is None:
            self._ensure_fallback_label()
            return False
        layout = self.layout()
        self._gl_view = gl.GLViewWidget(self)
        self._gl_view.setBackgroundColor('#202833' if self._theme_dark else '#e8edf2')
        self._grid = gl.GLGridItem()
        self._grid.setSize(500.0, 500.0)
        self._grid.setSpacing(20.0, 20.0)
        self._gl_view.addItem(self._grid)
        layout.addWidget(self._gl_view, 1)
        self._terrain_pool = QThreadPool(self)
        self._terrain_pool.setMaxThreadCount(1)
        self._terrain_signals = _TerrainSignals(self)
        self._terrain_signals.finished.connect(self._on_terrain_finished)
        self._terrain_signals.notice.connect(self.local_dem_notice)
        return True

    def shutdown(self) -> None:
        """停掉地形线程池并断开回包信号（关闭视图 / 测试 teardown 时调用）。

        与 :meth:`ui.widgets.map_view.TileLayer.shutdown` 同因：``QThreadPool``
        析构会 ``waitForDone()``，而 ``_TerrainWorker`` 里的两个 ``urlopen``
        timeout=15 —— 有地形瓦片在途时关闭视图会卡住主线程。
        """
        if self._terrain_shutdown:
            return
        self._terrain_shutdown = True
        self._terrain_cancel.set()
        signals = getattr(self, '_terrain_signals', None)
        pool = getattr(self, '_terrain_pool', None)
        if signals is not None:
            try:
                signals.finished.disconnect(self._on_terrain_finished)
                signals.notice.disconnect(self.local_dem_notice)
            except (RuntimeError, TypeError):
                pass
        self._terrain_generation += 1   # 立即使在途地形任务失效
        if pool is not None:
            pool.clear()
            # Drain through the Qt binding while it releases the GIL. Leaving
            # Python QRunnables active for C++ parent destruction can deadlock.
            pool.waitForDone()

    def __del__(self) -> None:
        # 与 TileLayer.__del__ 同理：析构阶段不可抛，但不留静默 pass（门禁
        # 把无说明的 except 计为技术债，真出问题也要有线索）。
        try:
            self.shutdown()
        except Exception as exc:  # noqa: BLE001 — 析构阶段不可抛
            _LOGGER.debug('Trajectory3DView 析构时 shutdown 失败（%s）', exc)

    # ------------------------------------------------------------ 数据
    def set_tracks(self, tracks, colors: dict | None = None) -> None:
        """设置测线轨迹：颜色与平面图一致，坐标归一化到局部原点。

        tracks: SpatialTrack 列表（鸭子类型取属性）；colors: {line_id: '#rrggbb'}。
        坐标系可识别时后台构建真实地形，完成后自动替换平面网格。
        首次调用触发 GLViewWidget 的惰性创建。
        """
        if not self._ensure_gl_view():
            return
        for item in self._line_items:
            self._gl_view.removeItem(item)
        self._line_items = []
        self._clear_terrain()
        self._terrain_generation += 1   # 立即使上一批地形任务失效
        colors = dict(colors or {})

        arrays = []
        epsg = None
        lonlat_like = True
        for track in tracks or []:
            points = list(getattr(track, 'points', ()) or ())
            if not points:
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
            if np.count_nonzero(finite) < 1:
                continue
            arrays.append((str(getattr(track, 'line_id', '') or ''),
                           xyz[finite], gxyz[finite]))
            if np.nanmax(np.abs(xyz[:, :2])) >= 1000.0:
                lonlat_like = False
            if epsg is None:
                epsg = extract_epsg(getattr(track, 'coordinate_system', ''))
        if not arrays:
            # 无有效测线 → 回到空态（并清掉可能残留的 GL 内容）
            self._clear_tracks_content()
            return

        # 坐标系启发：无 EPSG 且数值像经纬度 → 按 EPSG:4326
        if epsg is None and lonlat_like:
            epsg = 4326
        # 地形包围盒用原始源坐标计算（必须在 4326→Mercator 显示转换之前，
        # 否则会把 Mercator 米当经纬度再转一遍，地形整个失效）
        terrain_bbox = None
        if epsg is not None:
            raw_xyz = np.concatenate([xyz for _lid, xyz, _g in arrays])
            pad_x = max((raw_xyz[:, 0].max() - raw_xyz[:, 0].min()) * 0.05, 1e-6)
            pad_y = max((raw_xyz[:, 1].max() - raw_xyz[:, 1].min()) * 0.05, 1e-6)
            terrain_bbox = (float(raw_xyz[:, 0].min() - pad_x),
                            float(raw_xyz[:, 1].min() - pad_y),
                            float(raw_xyz[:, 0].max() + pad_x),
                            float(raw_xyz[:, 1].max() + pad_y))
        if epsg == 4326:
            # 经纬度（度）→ Web Mercator（米）。否则 xy 跨度仅 ~0.01°，
            # 在高程（百米级）/网格尺度下测线塌缩成一根竖线（营山数据实测）
            arrays = [(lid, _lonlat_xyz_to_mercator(xyz),
                       _lonlat_xyz_to_mercator(gxyz))
                      for lid, xyz, gxyz in arrays]

        # 全体点减均值 → 局部原点，z 同样归一化避免相机被大高程数值拉远
        origin = np.mean(np.concatenate([xyz for _lid, xyz, _g in arrays]), axis=0)
        self._origin = origin
        self._track_data = [(line_id, colors.get(line_id, constants.CHART_TRACK_DEFAULT), xyz)
                            for line_id, xyz, _g in arrays]
        # 测线估算地面散点（显示坐标系，与地形网格同坐标 → 可直接 IDW）
        gcat = np.concatenate([g for _lid, _xyz, g in arrays])
        gok = np.isfinite(gcat).all(axis=1)
        self._ground_points = gcat[gok] if np.count_nonzero(gok) else None
        extent = 0.0
        for _lid, _color, xyz in self._track_data:
            extent = max(extent,
                         float(np.abs((xyz - origin)[:, :2]).max()), 1.0)
        self._terrain_payload = None
        self._render_lines()
        self._empty_overlay.setVisible(False)

        # 网格随数据范围调整，相机距离/中心自动适配
        self._extent = extent
        self._reset_camera()

        # 坐标系可识别 → 后台构建真实地形
        self._terrain_src = (epsg, terrain_bbox) if terrain_bbox is not None else None
        self._start_terrain_build()

    def _clear_tracks_content(self) -> None:
        """清空场景中的测线/地形/栅栏/切片并回到空态（无有效测线时调用）。"""
        if self._gl_view is not None:
            for item in self._line_items:
                self._gl_view.removeItem(item)
            self._clear_fences_gl()
            self._clear_slice_gl()
            self._clear_terrain()
        self._line_items = []
        self._track_data = []
        self._ground_points = None
        self._terrain_payload = None
        self._terrain_generation += 1   # 使进行中的地形任务失效
        self._empty_overlay.setVisible(True)
        self._empty_overlay.raise_()

    def set_terrain_source(self, mode: str) -> None:
        """地形来源：'online' 在线下载 / 'local_dem' 本地 DEM /
        'estimated' 测线数据估算（轨迹海拔 − 离地高度插值成网格）。
        切换后立即按新来源重建地形；来源数据不足时自动回退在线下载。"""
        mode = str(mode)
        if mode not in ('online', 'local_dem', 'estimated'):
            return
        changed = mode != self._terrain_source
        self._terrain_source = mode
        if not changed or self._gl_view is None or self._terrain_src is None:
            return
        self._terrain_generation += 1   # 使进行中的地形任务失效
        self._start_terrain_build()

    def set_local_dem(self, dem: dict | None) -> None:
        """设置/清除本地 DEM 格网（load_xyz_grid 返回值；None = 清除）。

        仅当当前地形来源为 'local_dem' 时参与地形构建；
        影像贴图不受影响（仍在线下载）。
        """
        self._local_dem = dem
        if dem is None:
            self.local_dem_notice.emit('')
        if self._gl_view is None or self._terrain_src is None:
            return
        self._terrain_generation += 1   # 使进行中的地形任务失效
        self._start_terrain_build()

    def _start_terrain_build(self) -> None:
        """按当前地形源（本地 DEM / 在线瓦片）启动一次后台地形构建。"""
        if self._terrain_shutdown or self._terrain_src is None or self._terrain_pool is None:
            return
        epsg, terrain_bbox = self._terrain_src
        # pyproj 坐标换算在 GUI 线程预计算（工作线程碰 PROJ 会段错误），
        # worker 只拿预计算结果做下载与采样
        prep = self._prepare_terrain(epsg, terrain_bbox)
        if prep is not None:
            self._terrain_pool.start(_TerrainWorker(
                self._terrain_generation, prep,
                _TERRAIN_CACHE_ROOT, self._terrain_signals, self._terrain_cancel))

    # ------------------------------------------------------------ 视角 / 右键菜单
    def _reset_camera(self) -> None:
        """按记录的数据范围重置网格尺寸与相机（右键"重置视角"同用）。"""
        if self._gl_view is None or self._grid is None:
            return
        extent = self._extent
        grid_size = max(extent * 2.0, 100.0)
        self._grid.setSize(grid_size, grid_size)
        self._grid.setSpacing(grid_size / 20.0, grid_size / 20.0)
        # 有地形时网格保持隐藏（旧逻辑：set_tracks 先清地形再显网格，等价）
        self._grid.setVisible(self._terrain_item is None)
        self._gl_view.setCameraPosition(
            distance=max(extent * 2.5, 100.0), elevation=40.0, azimuth=45.0)
        _, vec = _gl_state()
        self._gl_view.opts['center'] = vec(0.0, 0.0, 0.0)

    def _show_context_menu(self, pos=None) -> None:
        if not self._ensure_gl_view():
            return
        from qfluentwidgets import Action
        menu = make_menu(self)
        add_action(menu, FIF.ROTATE, '重置视角', self._reset_camera)
        add_action(menu, None, '顶视', lambda: self._set_camera_preset('top'))
        add_action(menu, None, '斜视 45°',
                   lambda: self._set_camera_preset('oblique'))
        add_action(menu, None, '侧视', lambda: self._set_camera_preset('side'))
        menu.addSeparator()
        terrain_action = Action('显示地形')
        terrain_action.setCheckable(True)
        terrain_action.setChecked(
            self._terrain_item is not None and self._terrain_item.visible())
        terrain_action.triggered.connect(self._toggle_terrain)
        menu.addAction(terrain_action)
        grid_action = Action('显示网格')
        grid_action.setCheckable(True)
        grid_action.setChecked(self._grid is not None and self._grid.visible())
        grid_action.triggered.connect(self._toggle_grid)
        menu.addAction(grid_action)
        menu.addSeparator()
        add_action(menu, FIF.SAVE, '导出截图 PNG…', self._export_screenshot)
        show_menu(menu, self.mapToGlobal(pos if pos is not None else self.rect().center()))

    def _set_camera_preset(self, preset: str) -> None:
        """视角预设：顶视 / 斜视 45° / 侧视（距离与中心保持不动）。"""
        if self._gl_view is None:
            return
        elevation, azimuth = {'top': (89.0, -90.0),
                              'oblique': (45.0, 45.0),
                              'side': (8.0, 0.0)}[preset]
        self._gl_view.setCameraPosition(elevation=elevation, azimuth=azimuth)

    def _export_screenshot(self) -> None:
        """GL 视图内容导出 PNG（grabFramebuffer 抓取帧缓冲）。"""
        from PyQt6.QtCore import QDateTime

        from ui import file_dialogs
        stamp = QDateTime.currentDateTime().toString('yyyyMMdd_HHmmss')
        path, _selected = file_dialogs.getSaveFileName(
            self, '导出三维视图截图', f'view3d_{stamp}.png', 'PNG 图片 (*.png)')
        if path:
            self._gl_view.grabFramebuffer().save(path, 'PNG')

    def _toggle_terrain(self, checked: bool) -> None:
        if self._terrain_item is not None:
            self._terrain_item.setVisible(bool(checked))

    def _toggle_grid(self, checked: bool) -> None:
        if self._grid is not None:
            self._grid.setVisible(bool(checked))

    # ------------------------------------------------------------ 地形
    def _prepare_terrain(self, epsg: int, bbox: tuple) -> dict | None:
        """GUI 线程预计算地形任务的全部 pyproj 坐标换算。

        PROJ C 库在 QThreadPool 工作线程内创建 Transformer 会在 proj.dll
        段错误（native-crash.log 实证），故所有换算集中在此处（GUI 线程，
        与地图换算同线程、天然无并发）；worker 只做 urllib 下载与 numpy。
        返回 dict(zoom, tile_range, gx, gy, mx, my, shape)；失败返回 None
        （降级为平面网格）。
        """
        try:
            from ui.widgets.proj_safe import LockedTransformer
            x_min, y_min, x_max, y_max = bbox
            to_lonlat = LockedTransformer(epsg, 4326)
            lons, lats = to_lonlat.transform(
                [x_min, x_min, x_max, x_max], [y_min, y_min, y_max, y_max])
            zoom, x0, x1, y0, y1 = tile_grid_for_bbox(
                min(lons), min(lats), max(lons), max(lats))
            # 源坐标系规则网格 → 经纬度 → Mercator 米（worker 内双线性采样用）
            steps_x = int(_TERRAIN_GRID)
            steps_y = int(_TERRAIN_GRID)
            gx = np.linspace(x_min, x_max, steps_x)
            gy = np.linspace(y_min, y_max, steps_y)
            mesh_x, mesh_y = np.meshgrid(gx, gy)
            lon, lat = to_lonlat.transform(mesh_x.ravel(), mesh_y.ravel())
            mx, my = LockedTransformer(4326, 3857).transform(lon, lat)
            gx_out, gy_out = gx, gy
            if int(epsg) == 4326:
                # 显示坐标已转 Mercator 米（见 set_tracks），地形网格同步：
                # mx 仅随 lon 变、my 仅随 lat 变，可取 1D 网格轴
                mx2 = np.asarray(mx, dtype=float).reshape(mesh_x.shape)
                my2 = np.asarray(my, dtype=float).reshape(mesh_x.shape)
                gx_out = mx2[0, :]
                gy_out = my2[:, 0]
            imagery = self._plan_imagery(
                np.asarray(lon), np.asarray(lat),
                np.asarray(mx, dtype=float), steps_x)
            prep = {'zoom': zoom, 'tile_range': (x0, x1, y0, y1),
                    'gx': gx_out, 'gy': gy_out,
                    'mx': np.asarray(mx, dtype=float),
                    'my': np.asarray(my, dtype=float),
                    'shape': mesh_x.shape,
                    'imagery': imagery}
            if self._terrain_source == 'estimated':
                # 测线数据估算：地面散点（显示坐标系）IDW 插值到显示网格，
                # 免高程瓦片下载；散点不足回退在线下载并提示
                gp = self._ground_points
                if gp is not None and len(gp) >= 4:
                    qmesh_x, qmesh_y = np.meshgrid(gx_out, gy_out)
                    prep['estimate'] = {
                        'px': np.asarray(gp[:, 0], dtype=float),
                        'py': np.asarray(gp[:, 1], dtype=float),
                        'pz': np.asarray(gp[:, 2], dtype=float),
                        'qx': qmesh_x.ravel(), 'qy': qmesh_y.ravel()}
                    self.local_dem_notice.emit(
                        '地形来自测线数据估算（轨迹海拔 − 离地高度），'
                        '仅为近似地表，精度低于实测 DEM')
                else:
                    self.local_dem_notice.emit(
                        '测线数据缺少离地高度/地表高程信息，已回退在线下载地形')
            # 本地 DEM（WGS84 经纬度格网）：轴换算到 Mercator 米交给 worker
            # 采样（Mercator x 仅随经度、y 仅随纬度，可 1D 分别换算）
            elif self._terrain_source == 'local_dem' and self._local_dem is not None:
                dlons = np.asarray(self._local_dem['lons'], dtype=float)
                dlats = np.asarray(self._local_dem['lats'], dtype=float)
                to_merc = LockedTransformer(4326, 3857)
                dmx, _ = to_merc.transform(dlons, np.zeros_like(dlons))
                _, dmy = to_merc.transform(np.zeros_like(dlats), dlats)
                prep['local_dem'] = {
                    'elev': np.asarray(self._local_dem['elev'], dtype=np.float32),
                    'mx': np.asarray(dmx, dtype=float),
                    'my': np.asarray(dmy, dtype=float)}
                # 覆盖检查：未覆盖区域采样为 NaN → 被均值填平，提前提示
                if dem_covers_bbox(self._local_dem,
                                   (min(lons), min(lats),
                                    max(lons), max(lats))):
                    self.local_dem_notice.emit('')
                else:
                    self.local_dem_notice.emit(
                        '本地 DEM 未完全覆盖当前测区，未覆盖区域地形将被填平')
            elif self._terrain_source == 'local_dem':
                self.local_dem_notice.emit('未导入本地 DEM 文件，使用在线下载地形')
            else:
                self.local_dem_notice.emit('')
            return prep
        except Exception as exc:  # noqa: BLE001 - 换算失败降级平面网格
            _LOGGER.debug('地形预计算失败: %s', exc)
            return None

    def _plan_imagery(self, lon, lat, mx, steps_x: int) -> dict | None:
        """影像贴图预计算（GUI 线程）：GCJ-02 全局像素坐标 + 瓦片范围。

        高德影像是 GCJ-02：按 G = wgs84_to_gcj02(L) 采样顶点 L 处的像素，
        等效把影像内容反投影回 WGS84 位置，与测线 / DEM 对齐（2D 地图同理）。
        级别按网格间距选取（不超过源上限 18），瓦片总数超预算则逐级下降。
        返回 dict(zoom, tile_range, qpx, qpy)；失败返回 None（退回色表着色）。
        """
        try:
            # 网格间距（米）：4326 时经度是度，必须用 Mercator 跨度估算
            merc_span = max(float(mx.max() - mx.min()), 1.0)
            spacing = max(merc_span / max(int(steps_x) - 1, 1), 1.0)
            # 比网格间距再高一级：相机拉近时影像依然清晰（瓦片预算内）
            izoom = max(3, min(TILE_SOURCE_MAX_ZOOM.get('gaode_img', 18),
                               zoom_for_resolution(spacing) + 1))
            gcj = [wgs84_to_gcj02(lo, la) for lo, la in zip(lon, lat)]
            while True:
                qpx = np.asarray([lonlat_to_tile(g[0], g[1], izoom)[0] * 256.0
                                  for g in gcj])
                qpy = np.asarray([lonlat_to_tile(g[0], g[1], izoom)[1] * 256.0
                                  for g in gcj])
                n = 2 ** izoom
                ix0 = max(0, int(qpx.min() // 256))
                ix1 = min(n - 1, int(qpx.max() // 256))
                iy0 = max(0, int(qpy.min() // 256))
                iy1 = min(n - 1, int(qpy.max() // 256))
                if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) <= 96 or izoom <= 3:
                    break
                izoom -= 1
            return {'zoom': izoom, 'tile_range': (ix0, ix1, iy0, iy1),
                    'qpx': qpx, 'qpy': qpy}
        except Exception as exc:  # noqa: BLE001 - 失败退回色表着色
            _LOGGER.debug('影像采样预计算失败: %s', exc)
            return None
    def _clear_terrain(self) -> None:
        if self._terrain_item is not None and self._gl_view is not None:
            release_texture = getattr(self._terrain_item, 'release_image_texture', None)
            if release_texture is not None:
                try:
                    self._gl_view.makeCurrent()
                    release_texture()
                except Exception as exc:
                    _LOGGER.debug('纹理释放失败: %s', exc)
                finally:
                    self._gl_view.doneCurrent()
            self._gl_view.removeItem(self._terrain_item)
        self._terrain_item = None

    def _on_terrain_finished(self, generation: int, payload) -> None:
        """地形网格就绪：留存 payload 并重建场景（过期代次直接丢弃）。"""
        if generation != self._terrain_generation or not payload:
            return
        gl, _ = _gl_state()
        if self._gl_view is None or gl is None or self._origin is None:
            return
        self._terrain_payload = payload
        self._render_lines()     # 贴地模式此刻起有 DEM 可采样
        self._render_terrain()

    # ------------------------------------------------------------ 显示模式
    def set_vertical_exaggeration(self, factor: float) -> None:
        """垂直夸张系数（仅显示缩放 z，不动数据）；默认 1.0。"""
        self._exag = max(0.1, float(factor))
        self._rebuild_scene()

    def set_track_drape(self, enabled: bool) -> None:
        """测线贴地开关：开 = 测线高程改从 DEM 采样并抬升
        max(数据范围*5%, 2m)（RTK 失锁 / 高程噪声大时测线仍干净贴地）；
        关 = 原始 GPS 高程。"""
        self._drape = bool(enabled)
        self._rebuild_scene()

    def set_imagery_enabled(self, enabled: bool) -> None:
        """地形影像贴图开关：开 = 高德卫星影像逐顶点着色；
        关（或影像不可用）= gist_earth 高程色表。"""
        self._imagery_on = bool(enabled)
        self._render_terrain()

    # ------------------------------------------------------------ 三维栅栏图与水平切片
    def set_bscan_fences(self, fences: dict[str, dict] | None) -> None:
        """设置各测线的 B-Scan 垂直栅栏图数据：{line_id: {'matrix', 'depth_m', 'vmax'}}。"""
        self._fence_specs = dict(fences or {})
        self._render_fences()

    def set_fence_visible(self, visible: bool) -> None:
        self._fence_visible = bool(visible)
        self._render_fences()

    def set_fence_opacity(self, opacity: float) -> None:
        self._fence_opacity = float(np.clip(float(opacity), 0.05, 1.0))
        self._render_fences()

    def clear_fences(self) -> None:
        self._fence_specs = {}
        self._clear_fences_gl()

    def set_horizontal_slice(
        self,
        payload: dict | None,
        z_elevation_m: float = 0.0,
        *,
        opacity: float = 0.72,
    ) -> None:
        """在三维视图中叠加联动水平 C-Scan 切片面（payload=None 时清除）。"""
        if payload is None:
            self._slice_spec = None
            self._clear_slice_gl()
            return
        self._slice_spec = {
            'payload': dict(payload),
            'z_elevation_m': float(z_elevation_m),
            'opacity': float(np.clip(float(opacity), 0.05, 1.0)),
        }
        self._render_horizontal_slice()

    def set_slice_visible(self, visible: bool) -> None:
        self._slice_visible = bool(visible)
        self._render_horizontal_slice()

    def clear_horizontal_slice(self) -> None:
        self._slice_spec = None
        self._clear_slice_gl()

    def _clear_fences_gl(self) -> None:
        if self._gl_view is not None:
            for item in self._fence_items:
                self._gl_view.removeItem(item)
        self._fence_items = []

    def _clear_slice_gl(self) -> None:
        if self._gl_view is not None and self._slice_item is not None:
            self._gl_view.removeItem(self._slice_item)
        self._slice_item = None

    def _render_fences(self) -> None:
        """沿每条测线轨迹向下构建 B-Scan 三维栅栏曲面。"""
        self._clear_fences_gl()
        if not self._fence_visible or not self._fence_specs or not self._track_data:
            return
        if self._gl_view is None or self._origin is None:
            return
        gl, _ = _gl_state()
        if gl is None:
            return
        origin = self._origin
        for line_id, _color, xyz in self._track_data:
            spec = self._fence_specs.get(line_id)
            if not spec:
                continue
            built = build_bscan_fence_mesh(
                xyz,
                spec['matrix'],
                float(spec.get('depth_m', 5.0)),
                origin=origin,
                exag=self._exag,
                opacity=self._fence_opacity,
                vmax=spec.get('vmax'),
            )
            if built is None:
                continue
            vertices, faces, colors = built
            mesh = gl.GLMeshItem(
                vertexes=vertices,
                faces=faces,
                vertexColors=colors,
                smooth=False,
                drawEdges=False,
                glOptions='translucent',
            )
            self._gl_view.addItem(mesh)
            self._fence_items.append(mesh)

    def _render_horizontal_slice(self) -> None:
        """在三维空间中渲染水平 C-Scan 切片面。"""
        self._clear_slice_gl()
        if not self._slice_visible or self._slice_spec is None:
            return
        if self._gl_view is None or self._origin is None:
            return
        gl, _ = _gl_state()
        if gl is None:
            return
        epsg = self._terrain_src[0] if self._terrain_src is not None else None
        built = build_horizontal_slice_mesh(
            self._slice_spec['payload'],
            self._slice_spec['z_elevation_m'],
            origin=self._origin,
            exag=self._exag,
            opacity=self._slice_spec['opacity'],
            epsg=epsg,
        )
        if built is None:
            return
        vertices, faces, colors = built
        mesh = gl.GLMeshItem(
            vertexes=vertices,
            faces=faces,
            vertexColors=colors,
            smooth=False,
            drawEdges=False,
            glOptions='translucent',
        )
        self._gl_view.addItem(mesh)
        self._slice_item = mesh

    def _rebuild_scene(self) -> None:
        if self._track_data:
            self._render_lines()
            self._render_fences()
        if self._slice_spec is not None:
            self._render_horizontal_slice()
        if self._terrain_payload is not None:
            self._render_terrain()

    def _render_lines(self) -> None:
        """按当前模式（原始高程 / 贴地 + 垂直夸张）重建测线 GL 项。"""
        if self._gl_view is None or self._origin is None:
            return
        gl, _ = _gl_state()
        for item in self._line_items:
            self._gl_view.removeItem(item)
        self._line_items = []
        origin = self._origin
        payload = self._terrain_payload
        dem_mean = (float(np.mean(payload['z']))
                    if payload is not None else 0.0)
        for line_id, color, xyz in self._track_data:
            local = xyz - origin
            if self._drape and payload is not None:
                zs = sample_bilinear(payload['z'], payload['gx'],
                                     payload['gy'], xyz[:, 0], xyz[:, 1])
                # 抬升量随数据范围取：2m 在百米级场景下会贴进地表看不见
                lift = max(self._extent * 0.05, 2.0)
                zt = np.where(np.isfinite(zs), zs + lift, xyz[:, 2])
                # 与地形同一夸张变换（关于 DEM 均值），贴地间距随夸张同步
                local = local.copy()
                local[:, 2] = (zt - dem_mean) * self._exag
            item = gl.GLLinePlotItem(
                pos=local, color=color, width=2.0,
                antialias=True, mode='line_strip',
                # 默认 'additive' 不写深度：地形后画会把贴地线整个覆盖
                # （贴地模式线贴着地表投影全落在地形像素上 → 不可见）。
                # 'opaque' 走正常深度管线，贴地线 +lift 恒在地表之上可见
                glOptions='opaque')
            self._gl_view.addItem(item)
            self._line_items.append(item)

    def _render_terrain(self) -> None:
        """按当前夸张系数 / 贴地模式 / 影像开关重建地形 GL 项。"""
        payload = self._terrain_payload
        gl, _ = _gl_state()
        if (payload is None or self._gl_view is None or gl is None
                or self._origin is None):
            return
        try:
            origin = self._origin
            x = np.asarray(payload['gx'], dtype=float) - origin[0]
            y = np.asarray(payload['gy'], dtype=float) - origin[1]
            z = np.asarray(payload['z'], dtype=float)   # (len(gy), len(gx))
            z_mean = float(np.mean(z))
            # 垂直夸张：关于 DEM 均值缩放起伏；非贴地模式做高程基准对齐：
            # GPS 轨迹常为椭球高、DEM 为正常高，存在系统性基准差
            # （营山实测约 -44m），用测线 footprint 处的中位偏差平移地形，
            # 保留两侧真实起伏关系（旧"整体下沉到测线以下"会把地形压到
            # 任意远，轨迹看似悬空，且坡向对比失去意义）
            z_disp = (z - z_mean) * self._exag
            if (not self._drape and self._line_items
                    and payload.get('datum_align', True)):
                gx = np.asarray(payload['gx'], dtype=float)
                gy = np.asarray(payload['gy'], dtype=float)
                offsets = []
                for _lid, _color, xyz in self._track_data:
                    under = sample_bilinear(z, gx, gy, xyz[:, 0], xyz[:, 1])
                    valid = np.isfinite(under)
                    if np.count_nonzero(valid) >= 8:
                        offsets.append(float(np.median(xyz[valid, 2] - under[valid])))
                if offsets:
                    z_disp = z_disp + float(np.median(np.asarray(offsets)))
                else:
                    # DEM 未覆盖测线（离线/局部瓦片缺失）：退回整体下沉，
                    # 保证 GPS 高程测线不被地形埋住（同旧行为）
                    line_z_min = min(float(li.pos[:, 2].min())
                                     for li in self._line_items)
                    margin = max(self._extent * 0.01, 1.0)
                    sink = line_z_min - margin - float(z_disp.max())
                    if sink < 0.0:
                        z_disp = z_disp + sink
            # 顶点色兜底：gist_earth 陆地段色表（影像缺失/关闭时用）
            z_min = float(z_disp.min())
            z_span = max(float(z_disp.max()) - z_min, 1e-6)
            z_norm = (z_disp - z_min) / z_span
            lut = _terrain_cmap().getLookupTable(0.0, 1.0, 256)
            z_land = 0.38 + 0.62 * z_norm   # 低端深海深蓝对陆地发黑
            colors = lut[np.clip(
                (z_land * 255.0).astype(np.int64), 0, 255)]
            if colors.shape[-1] == 3:
                # GLSurfacePlotItem 顶点色必须 4 通道（RGB 会错行读 VBO）
                alpha = np.full(colors.shape[:-1] + (1,), 255, dtype=np.uint8)
                colors = np.concatenate([colors, alpha], axis=-1)
            colors = np.ascontiguousarray(colors, np.uint8)
            # 影像贴图：有效顶点覆盖为真实影像 RGB
            img = payload.get('imagery') if self._imagery_on else None
            if img is not None:
                img = np.asarray(img, dtype=np.float32)
                if img.shape[:2] == z.shape:
                    valid = np.isfinite(img).all(axis=-1)
                    if valid.any():
                        colors[..., :3][valid] = np.clip(
                            img[valid], 0.0, 255.0).astype(np.uint8)
            # 轻量方向山体阴影调制：增强地形微起伏立体感而不压暗影像
            dx_m = float(np.median(np.abs(np.diff(x)))) if len(x) >= 2 else 1.0
            dy_m = float(np.median(np.abs(np.diff(y)))) if len(y) >= 2 else 1.0
            shade = _compute_hillshade(z_disp, dx_m, dy_m)
            light = (0.78 + 0.30 * shade)[..., None]
            colors[..., :3] = np.clip(
                colors[..., :3].astype(np.float32) * light, 0.0, 255.0
            ).astype(np.uint8)
            self._clear_terrain()
            _register_terrain_shader()
            # z/colors 转置为 (len(x), len(y))：pyqtgraph 期望 x 为第一维
            z_mesh = np.ascontiguousarray(z_disp.T)
            fallback_colors = np.ascontiguousarray(colors.transpose(1, 0, 2), np.uint8)
            image_atlas = payload.get('image_atlas') if self._imagery_on else None
            image_uv = payload.get('image_uv')
            item = None
            if image_atlas is not None and image_uv is not None:
                try:
                    from ui.widgets.textured_surface import make_textured_surface
                    item = make_textured_surface(
                        gl=gl, x=x, y=y, z=z_mesh,
                        uv=np.ascontiguousarray(image_uv.transpose(1, 0, 2)),
                        image=image_atlas, light=np.ascontiguousarray(light[..., 0].T),
                        fallback_colors=fallback_colors, fallback_shader=_TERRAIN_SHADER)
                except Exception as exc:
                    _LOGGER.warning('影像纹理初始化失败，保留逐顶点着色: %s', exc)
            if item is None:
                item = gl.GLSurfacePlotItem(
                    x=x, y=y, z=z_mesh, colors=fallback_colors,
                    shader=_TERRAIN_SHADER, smooth=True)
            self._gl_view.addItem(item)
            self._terrain_item = item
            self._grid.setVisible(False)   # 地形就位后隐藏平面网格
        except Exception as exc:  # noqa: BLE001 - 构建失败保留平面网格
            _LOGGER.debug('地形渲染失败: %s', exc)

    # ------------------------------------------------------------ 主题
    def apply_theme(self, dark: bool) -> None:
        """深浅主题使用低干扰中性色底；GL 未建时缓存语义值。"""
        self._theme_dark = bool(dark)
        if self._gl_view is not None:
            self._gl_view.setBackgroundColor('#202833' if dark else '#e8edf2')


__all__ = ['Trajectory3DView', 'build_bscan_fence_mesh', 'build_horizontal_slice_mesh']
