# -*- coding: utf-8 -*-
"""Tests for GeoTIFF, DXF R12, and KML 2.2 engineering exports."""
from __future__ import annotations

from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from core.engineering_exports import (
    export_grid_geotiff,
    export_spatial_dxf,
    export_spatial_kml,
)


def _parse_tiff_ifd(raw: bytes) -> dict[int, tuple[int, int, bytes]]:
    assert raw[:2] == b"II"
    version, ifd_offset = struct.unpack_from("<HI", raw, 2)
    assert version == 42
    count = struct.unpack_from("<H", raw, ifd_offset)[0]
    tags: dict[int, tuple[int, int, bytes]] = {}
    pos = ifd_offset + 2
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 12: 8}
    for _ in range(count):
        tag, ftype, fcount, val_raw = struct.unpack_from("<HHI4s", raw, pos)
        pos += 12
        total_bytes = type_sizes[ftype] * fcount
        if total_bytes <= 4:
            payload = val_raw[:total_bytes]
        else:
            offset = struct.unpack("<I", val_raw)[0]
            payload = raw[offset : offset + total_bytes]
        tags[tag] = (ftype, fcount, payload)
    return tags


def test_export_grid_geotiff_writes_valid_float32_geotiff_with_crs_and_nodata(tmp_path: Path) -> None:
    grid = np.array(
        [
            [1.25, np.nan, 3.5],
            [4.0, 5.5, -2.0],
        ],
        dtype=np.float32,
    )
    out = export_grid_geotiff(
        grid,
        x_origin_m=500000.0,
        y_origin_m=3400000.0,
        cell_size_m=0.5,
        destination=tmp_path / "cscan_slice.tif",
        epsg="EPSG:32648",
        nodata=-9999.0,
    )
    assert out.is_file()
    raw = out.read_bytes()
    tags = _parse_tiff_ifd(raw)

    assert struct.unpack("<I", tags[256][2])[0] == 3       # ImageWidth
    assert struct.unpack("<I", tags[257][2])[0] == 2       # ImageLength
    assert struct.unpack("<H", tags[258][2])[0] == 32      # BitsPerSample
    assert struct.unpack("<H", tags[339][2])[0] == 3       # IEEE Float
    assert struct.unpack("<3d", tags[33550][2]) == (0.5, 0.5, 0.0)
    tie = struct.unpack("<6d", tags[33922][2])
    assert tie == (0.0, 0.0, 0.0, 499999.75, 3400000.25, 0.0)
    geokeys = struct.unpack("<16H", tags[34735][2])
    assert 3072 in geokeys and 32648 in geokeys
    assert tags[42113][2].decode("ascii").rstrip("\x00") == "-9999"

    strip_offset = struct.unpack("<I", tags[273][2])[0]
    strip_len = struct.unpack("<I", tags[279][2])[0]
    restored = np.frombuffer(raw[strip_offset : strip_offset + strip_len], dtype="<f4").reshape(2, 3)
    assert restored[0, 0] == pytest.approx(1.25)
    assert restored[0, 1] == pytest.approx(-9999.0)
    assert restored[1, 2] == pytest.approx(-2.0)


def test_export_spatial_dxf_writes_layers_polylines_and_markers(tmp_path: Path) -> None:
    out = export_spatial_dxf(
        tmp_path / "site_deliverable.dxf",
        tracks=[{"name": "L01", "points": [(0.0, 0.0, 100.0), (10.0, 0.0, 101.0)]}],
        interfaces=[{"name": "L01_basal", "points": [(0.0, 0.0, 95.0), (10.0, 0.0, 96.0)]}],
        markers=[{"x": 5.0, "y": 0.0, "z": 98.0, "label": "Cavity-1"}],
    )
    text = out.read_text(encoding="utf-8")
    assert "AC1009" in text
    assert "MYGPR_TRACKS" in text
    assert "MYGPR_INTERFACES" in text
    assert "MYGPR_MARKERS" in text
    assert "POLYLINE" in text
    assert "VERTEX" in text
    assert "POINT" in text
    assert "Cavity-1" in text
    assert text.strip().endswith("EOF")


def test_export_spatial_kml_parses_as_valid_xml_with_escaped_labels(tmp_path: Path) -> None:
    out = export_spatial_kml(
        tmp_path / "site_earth.kml",
        tracks=[{"name": "Line <1>", "points": [(106.5001, 31.1001, 320.0), (106.5010, 31.1005, 322.0)]}],
        interfaces=[{"name": "Basal & Slide", "points": [(106.5001, 31.1001, 315.0), (106.5010, 31.1005, 317.0)]}],
        markers=[{"lon": 106.5005, "lat": 31.1003, "z": 318.0, "label": "Target A & B"}],
        epsg=4326,
        document_name="Yingshan <Demo>",
    )
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    placemarks = root.findall(".//kml:Placemark", ns)
    assert len(placemarks) == 3
    names = [pm.findtext("kml:name", default="", namespaces=ns) for pm in placemarks]
    assert "Line <1>" in names
    assert "Basal & Slide" in names
    assert "Target A & B" in names
