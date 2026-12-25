#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-dependency engineering GIS/CAD/Earth exporters (GeoTIFF, DXF R12, KML 2.2).

All writers are atomic (write hidden temp file, then rename into place) and
avoid heavy native GIS stacks so headless CLI, GUI, and Windows builds share
one deterministic implementation.
"""
from __future__ import annotations

import math
import re
import struct
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np


def parse_epsg_code(crs_text: str | int | None) -> int | None:
    """Extract an integer EPSG code from 'EPSG:32648', '32648', or an int."""
    if crs_text is None:
        return None
    if isinstance(crs_text, int) and crs_text > 0:
        return crs_text
    match = re.search(r"(\d{4,6})", str(crs_text))
    return int(match.group(1)) if match else None


def export_grid_geotiff(
    matrix: np.ndarray,
    *,
    x_origin_m: float,
    y_origin_m: float,
    cell_size_m: float,
    destination: str | Path,
    epsg: int | str | None = None,
    nodata: float = -9999.0,
) -> Path:
    """Write a standard uncompressed IEEE Float32 GeoTIFF (QGIS/ArcGIS/GDAL compatible).

    Parameters follow MyGPR's grid convention:
    - ``matrix`` shape is ``(nrows, ncols)`` with row 0 at the northernmost y
      and column 0 at the westernmost x.
    - ``x_origin_m`` / ``y_origin_m`` are the center coordinates of cell ``(0, 0)``.
      GeoTIFF tiepoint (PixelIsArea) is shifted by half a cell to the outer
      top-left corner ``(x_origin_m - cell/2, y_origin_m + cell/2)``.
    """
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"GeoTIFF 网格必须为非空二维数组，当前 shape={arr.shape}")
    cell = float(cell_size_m)
    if not np.isfinite(cell) or cell <= 0.0:
        raise ValueError("GeoTIFF 网格步长 cell_size_m 必须为有限正数。")

    nrows, ncols = int(arr.shape[0]), int(arr.shape[1])
    nodata_val = float(nodata)
    clean = np.where(np.isfinite(arr), arr, np.float32(nodata_val)).astype("<f4", copy=False)
    pixel_bytes = clean.tobytes()

    dest = Path(destination)
    if dest.suffix.lower() not in {".tif", ".tiff"}:
        dest = dest.with_suffix(".tif")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")

    epsg_code = parse_epsg_code(epsg)
    top_left_x = float(x_origin_m) - 0.5 * cell
    top_left_y = float(y_origin_m) + 0.5 * cell

    pixel_scale_bytes = struct.pack("<3d", cell, cell, 0.0)
    tiepoint_bytes = struct.pack("<6d", 0.0, 0.0, 0.0, top_left_x, top_left_y, 0.0)
    nodata_ascii = f"{nodata_val:g}\x00".encode("ascii")

    geokey_values: list[int] = []
    if epsg_code is not None:
        is_geographic = epsg_code in {4326, 4490, 4269, 4258}
        model_type = 2 if is_geographic else 1
        crs_key = 2048 if is_geographic else 3072
        # GeoTIFF v1.1.0 directory header + 3 keys (16 uint16 values)
        geokey_values = [
            1, 1, 0, 3,
            1024, 0, 1, model_type,   # GTModelTypeGeoKey
            1025, 0, 1, 1,            # GTRasterTypeGeoKey = PixelIsArea
            crs_key, 0, 1, epsg_code, # GeographicTypeGeoKey or ProjectedCSTypeGeoKey
        ]
    geokey_bytes = struct.pack(f"<{len(geokey_values)}H", *geokey_values) if geokey_values else b""

    # Build IFD entries: (tag, field_type, count, inline_or_bytes)
    # TIFF types: 2=ASCII, 3=SHORT, 4=LONG, 12=DOUBLE
    raw_entries: list[tuple[int, int, int, bytes | int]] = [
        (256, 4, 1, ncols),                           # ImageWidth
        (257, 4, 1, nrows),                           # ImageLength
        (258, 3, 1, 32),                              # BitsPerSample
        (259, 3, 1, 1),                               # Compression = None
        (262, 3, 1, 1),                               # PhotometricInterpretation = MinIsBlack
        (273, 4, 1, 0),                               # StripOffsets (patched below)
        (277, 3, 1, 1),                               # SamplesPerPixel
        (278, 4, 1, nrows),                           # RowsPerStrip
        (279, 4, 1, len(pixel_bytes)),                # StripByteCounts
        (339, 3, 1, 3),                               # SampleFormat = IEEE Float
        (33550, 12, 3, pixel_scale_bytes),            # ModelPixelScaleTag
        (33922, 12, 6, tiepoint_bytes),               # ModelTiepointTag
    ]
    if geokey_bytes:
        raw_entries.append((34735, 3, len(geokey_values), geokey_bytes))  # GeoKeyDirectoryTag
    raw_entries.append((42113, 2, len(nodata_ascii), nodata_ascii))       # GDAL_NODATA
    raw_entries.sort(key=lambda item: item[0])

    # Layout: 8-byte header | IFD (2 + 12*N + 4) | extra tag payloads | pixel strip
    ifd_offset = 8
    ifd_size = 2 + 12 * len(raw_entries) + 4
    extra_cursor = ifd_offset + ifd_size
    extra_chunks: list[bytes] = []
    packed_entries: list[bytes] = []

    # First pass: determine extra data offsets (skipping StripOffsets until end)
    tag_offsets: dict[int, int] = {}
    for tag, ftype, count, val in raw_entries:
        if isinstance(val, bytes) and len(val) > 4:
            tag_offsets[tag] = extra_cursor
            padded = val + (b"\x00" if len(val) % 2 else b"")
            extra_chunks.append(padded)
            extra_cursor += len(padded)

    strip_offset = extra_cursor
    for tag, ftype, count, val in raw_entries:
        if tag == 273:
            val_field = struct.pack("<I", strip_offset)
        elif isinstance(val, int):
            if ftype == 3:
                val_field = struct.pack("<HH", val, 0)
            else:
                val_field = struct.pack("<I", val)
        elif len(val) <= 4:
            val_field = val.ljust(4, b"\x00")
        else:
            val_field = struct.pack("<I", tag_offsets[tag])
        packed_entries.append(struct.pack("<HHI", tag, ftype, count) + val_field)

    header = struct.pack("<2sHI", b"II", 42, ifd_offset)
    ifd = struct.pack("<H", len(packed_entries)) + b"".join(packed_entries) + struct.pack("<I", 0)

    try:
        with tmp.open("wb") as fh:
            fh.write(header)
            fh.write(ifd)
            for chunk in extra_chunks:
                fh.write(chunk)
            fh.write(pixel_bytes)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _dxf_polyline(layer: str, points: Sequence[tuple[float, float, float]]) -> list[str]:
    clean = [
        (float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 and np.isfinite(p[2]) else 0.0)
        for p in points
        if len(p) >= 2 and np.isfinite(p[0]) and np.isfinite(p[1])
    ]
    if len(clean) < 2:
        return []
    lines = [
        "0", "POLYLINE",
        "8", layer,
        "66", "1",
        "70", "8",   # 3D polyline
        "10", "0.0", "20", "0.0", "30", "0.0",
    ]
    for x, y, z in clean:
        lines.extend([
            "0", "VERTEX",
            "8", layer,
            "70", "32",  # 3D polyline vertex
            "10", f"{x:.6f}",
            "20", f"{y:.6f}",
            "30", f"{z:.6f}",
        ])
    lines.extend(["0", "SEQEND", "8", layer])
    return lines


def _dxf_point_with_label(
    layer: str,
    x: float,
    y: float,
    z: float,
    label: str = "",
    text_height: float = 0.5,
) -> list[str]:
    if not (np.isfinite(x) and np.isfinite(y)):
        return []
    zv = float(z) if np.isfinite(z) else 0.0
    lines = [
        "0", "POINT",
        "8", layer,
        "10", f"{float(x):.6f}",
        "20", f"{float(y):.6f}",
        "30", f"{zv:.6f}",
    ]
    clean_label = str(label or "").replace("\r", " ").replace("\n", " ").strip()
    if clean_label:
        lines.extend([
            "0", "TEXT",
            "8", layer,
            "10", f"{float(x):.6f}",
            "20", f"{float(y):.6f}",
            "30", f"{zv:.6f}",
            "40", f"{float(text_height):.3f}",
            "1", clean_label,
        ])
    return lines


def export_spatial_dxf(
    destination: str | Path,
    *,
    tracks: Sequence[Mapping[str, Any]] = (),
    interfaces: Sequence[Mapping[str, Any]] = (),
    markers: Sequence[Mapping[str, Any]] = (),
) -> Path:
    """Write AutoCAD-compatible ASCII DXF R12 with separate track/interface/marker layers.

    Each item in ``tracks`` / ``interfaces`` is a mapping with ``points`` (sequence of
    ``(x, y)`` or ``(x, y, z)``) and optional ``name``.
    Each item in ``markers`` is a mapping with ``x``, ``y``, optional ``z`` and ``label``.
    """
    dest = Path(destination)
    if dest.suffix.lower() != ".dxf":
        dest = dest.with_suffix(".dxf")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")

    lines: list[str] = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER",
        "1", "AC1009",  # AutoCAD R12
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "TABLES",
        "0", "TABLE",
        "2", "LAYER",
        "70", "3",
        "0", "LAYER", "2", "MYGPR_TRACKS", "70", "0", "62", "5", "6", "CONTINUOUS",
        "0", "LAYER", "2", "MYGPR_INTERFACES", "70", "0", "62", "1", "6", "CONTINUOUS",
        "0", "LAYER", "2", "MYGPR_MARKERS", "70", "0", "62", "3", "6", "CONTINUOUS",
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ]

    for item in tracks:
        lines.extend(_dxf_polyline("MYGPR_TRACKS", item.get("points", ())))
    for item in interfaces:
        lines.extend(_dxf_polyline("MYGPR_INTERFACES", item.get("points", ())))
    for item in markers:
        lines.extend(
            _dxf_point_with_label(
                "MYGPR_MARKERS",
                float(item.get("x", float("nan"))),
                float(item.get("y", float("nan"))),
                float(item.get("z", 0.0) or 0.0),
                str(item.get("label", item.get("name", ""))),
            )
        )

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _build_wgs84_converter(epsg: int | str | None):
    code = parse_epsg_code(epsg)
    if code is None or code in {4326, 4490}:
        return lambda x, y: (float(x), float(y))
    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise RuntimeError(
            f"导出 KML 需要将 EPSG:{code} 转换为 WGS84 经纬度，但当前环境缺少 pyproj。"
        ) from exc
    transformer = Transformer.from_crs(f"EPSG:{code}", "EPSG:4326", always_xy=True)
    return lambda x, y: tuple(float(v) for v in transformer.transform(float(x), float(y)))


def _to_lonlat(point: Sequence[float], converter) -> tuple[float, float, float] | None:
    if len(point) < 2:
        return None
    x, y = float(point[0]), float(point[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    z = float(point[2]) if len(point) >= 3 and math.isfinite(float(point[2])) else 0.0
    lon, lat = converter(x, y)
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return None
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise ValueError(
            f"KML 坐标超出 WGS84 经纬度范围 ({lon:.4f}, {lat:.4f})；"
            "投影坐标请提供项目 EPSG 代码以便自动转换。"
        )
    return lon, lat, z


def export_spatial_kml(
    destination: str | Path,
    *,
    tracks: Sequence[Mapping[str, Any]] = (),
    interfaces: Sequence[Mapping[str, Any]] = (),
    markers: Sequence[Mapping[str, Any]] = (),
    epsg: int | str | None = None,
    document_name: str = "MyGPR Spatial Export",
) -> Path:
    """Write an OGC KML 2.2 file for Google Earth / QGIS with tracks, interfaces, and markers."""
    dest = Path(destination)
    if dest.suffix.lower() != ".kml":
        dest = dest.with_suffix(".kml")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")

    converter = _build_wgs84_converter(epsg)
    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        f"  <name>{xml_escape(str(document_name))}</name>",
        '  <Style id="trackStyle"><LineStyle><color>ffff8800</color><width>2.5</width></LineStyle></Style>',
        '  <Style id="interfaceStyle"><LineStyle><color>ff2222ee</color><width>3.0</width></LineStyle></Style>',
        '  <Style id="markerStyle"><IconStyle><color>ff33cc33</color><scale>1.0</scale></IconStyle></Style>',
    ]

    if tracks:
        parts.append("  <Folder><name>测线轨迹</name>")
        for idx, item in enumerate(tracks, start=1):
            coords: list[str] = []
            for pt in item.get("points", ()):
                converted = _to_lonlat(pt, converter)
                if converted is not None:
                    coords.append(f"{converted[0]:.7f},{converted[1]:.7f},{converted[2]:.3f}")
            if len(coords) < 2:
                continue
            name = xml_escape(str(item.get("name", f"Line-{idx}")))
            parts.extend([
                "    <Placemark>",
                f"      <name>{name}</name>",
                "      <styleUrl>#trackStyle</styleUrl>",
                "      <LineString><tessellate>1</tessellate><coordinates>",
                "        " + " ".join(coords),
                "      </coordinates></LineString>",
                "    </Placemark>",
            ])
        parts.append("  </Folder>")

    if interfaces:
        parts.append("  <Folder><name>解译界面</name>")
        for idx, item in enumerate(interfaces, start=1):
            coords = []
            for pt in item.get("points", ()):
                converted = _to_lonlat(pt, converter)
                if converted is not None:
                    coords.append(f"{converted[0]:.7f},{converted[1]:.7f},{converted[2]:.3f}")
            if len(coords) < 2:
                continue
            name = xml_escape(str(item.get("name", f"Interface-{idx}")))
            parts.extend([
                "    <Placemark>",
                f"      <name>{name}</name>",
                "      <styleUrl>#interfaceStyle</styleUrl>",
                "      <LineString><tessellate>1</tessellate><coordinates>",
                "        " + " ".join(coords),
                "      </coordinates></LineString>",
                "    </Placemark>",
            ])
        parts.append("  </Folder>")

    if markers:
        parts.append("  <Folder><name>标注目标</name>")
        for idx, item in enumerate(markers, start=1):
            pt = (
                float(item.get("lon", item.get("x", float("nan")))),
                float(item.get("lat", item.get("y", float("nan")))),
                float(item.get("z", 0.0) or 0.0),
            )
            use_conv = (lambda x, y: (x, y)) if ("lon" in item and "lat" in item) else converter
            converted = _to_lonlat(pt, use_conv)
            if converted is None:
                continue
            name = xml_escape(str(item.get("label", item.get("name", f"Target-{idx}"))))
            desc = xml_escape(str(item.get("description", "")))
            parts.extend([
                "    <Placemark>",
                f"      <name>{name}</name>",
                f"      <description>{desc}</description>" if desc else "",
                "      <styleUrl>#markerStyle</styleUrl>",
                f"      <Point><coordinates>{converted[0]:.7f},{converted[1]:.7f},{converted[2]:.3f}</coordinates></Point>",
                "    </Placemark>",
            ])
        parts.append("  </Folder>")

    parts.extend(["</Document>", "</kml>"])
    xml_text = "\n".join(line for line in parts if line != "") + "\n"
    try:
        tmp.write_text(xml_text, encoding="utf-8")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


__all__ = [
    "export_grid_geotiff",
    "export_spatial_dxf",
    "export_spatial_kml",
    "parse_epsg_code",
]
