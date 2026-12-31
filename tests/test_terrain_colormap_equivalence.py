"""Terrain display acceleration preserves the original color mapping."""
import numpy as np
import pytest


def test_terrain_lut_matches_original_and_does_not_call_matplotlib(monkeypatch):
    pg = pytest.importorskip("pyqtgraph")
    pytest.importorskip("matplotlib")
    from ui.widgets import trajectory_3d_view as view

    probe = np.linspace(0.0, 1.0, 1024)
    original = pg.colormap.getFromMatplotlib("gist_earth")
    expected = original.map(probe, mode="float")
    monkeypatch.setattr(view, "_TERRAIN_CMAP", None)

    def fail(*args, **kwargs):
        raise AssertionError("the renderer should not load Matplotlib")

    monkeypatch.setattr(pg.colormap, "getFromMatplotlib", fail)
    got = view._terrain_cmap().map(probe, mode="float")
    np.testing.assert_allclose(got, expected, rtol=0, atol=1.0/255.0)
