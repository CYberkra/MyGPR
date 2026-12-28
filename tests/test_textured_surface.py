"""Generic 2D texture atlas contract, independent of the surface mesh."""
import numpy as np

from ui.textured_surface import build_image_atlas


def test_texture_atlas_preserves_pixels_and_uv_order():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.full((4, 4, 3), 200, dtype=np.uint8)
    atlas, uv = build_image_atlas(
        {(2, 3): a, (3, 3): b}, (2, 3, 3, 3),
        [8.5, 15.5, 8.5, 15.5], [12.5, 12.5, 15.5, 15.5],
        (2, 2), tile_px=4)
    assert atlas.shape == (4, 8, 3)
    np.testing.assert_array_equal(atlas[:, :4], a)
    np.testing.assert_array_equal(atlas[:, 4:], b)
    np.testing.assert_allclose(uv[0, 0], [0.5 / 8, 0.5 / 4])
    np.testing.assert_allclose(uv[1, 1], [7.5 / 8, 3.5 / 4])
    assert uv.dtype == np.float32


def test_texture_atlas_missing_tiles_returns_fallback():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    assert build_image_atlas({(0, 0): a}, (0, 1, 0, 0),
                             [0.5], [0.5], (1, 1), tile_px=4) is None


def test_texture_atlas_limits_size_without_changing_uv():
    a = np.zeros((8, 8, 3), dtype=np.uint8)
    result = build_image_atlas({(0, 0): a}, (0, 0, 0, 0),
                              [4.0], [4.0], (1, 1), tile_px=8, max_size=4)
    atlas, uv = result
    assert atlas.shape == (4, 4, 3)
    np.testing.assert_allclose(uv, [[[0.5, 0.5]]])

def test_anisotropy_clamps_to_driver_limit_and_falls_back():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ui.textured_surface import _configure_anisotropy

    texture = Mock()
    texture.maximumAnisotropy.return_value = 4.0
    texture_type = SimpleNamespace(
        Feature=SimpleNamespace(AnisotropicFiltering=1),
        hasFeature=Mock(return_value=True))
    api = SimpleNamespace(glGetFloatv=Mock(return_value=4.0))
    assert _configure_anisotropy(texture, 8.0, texture_type, api) == 4.0
    texture.setMaximumAnisotropy.assert_called_once_with(4.0)
    texture.reset_mock()
    texture_type.hasFeature.return_value = False
    assert _configure_anisotropy(texture, 8.0, texture_type, api) == 1.0
    texture.setMaximumAnisotropy.assert_not_called()
    texture_type.hasFeature.return_value = True
    api.glGetFloatv.side_effect = RuntimeError("driver unavailable")
    assert _configure_anisotropy(texture, 8.0, texture_type, api) == 1.0
    texture.setMaximumAnisotropy.assert_not_called()


def test_atlas_failure_does_not_discard_existing_surface_payload(monkeypatch):
    from ui import textured_surface as module
    payload = {"z": np.zeros((2, 2)), "imagery": np.ones((2, 2, 3))}
    def fail(*args, **kwargs):
        raise ValueError("invalid texture")
    monkeypatch.setattr(module, "build_image_atlas", fail)
    module.add_image_atlas(payload, {}, (0, 0, 0, 0), [], [], (2, 2))
    assert set(payload) == {"z", "imagery"}
    np.testing.assert_array_equal(payload["z"], np.zeros((2, 2)))


def test_texture_construction_failure_falls_back_to_same_geometry(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip("OpenGL")
    from ui import textured_surface as module
    terrain = Mock()
    gl = SimpleNamespace(GLSurfacePlotItem=terrain)
    monkeypatch.setattr(module, "make_textured_surface", Mock(side_effect=RuntimeError("driver failure")))
    x = y = np.array([0., 1.])
    z = np.zeros((2, 2))
    colors = np.zeros((2, 2, 4), dtype=np.uint8)
    payload = {"image_atlas": np.zeros((2, 2, 3)), "image_uv": np.zeros((2, 2, 2))}
    assert module.create_surface(gl, x, y, z, colors, payload, True, "plain") is terrain.return_value
    assert terrain.call_args.kwargs["z"] is z
    np.testing.assert_array_equal(terrain.call_args.kwargs["colors"], colors.reshape(-1, 4))
