"""Native Windows GL checks on a synthetic regular surface only."""
import os
import subprocess
import sys
import textwrap
from importlib.util import find_spec

import pytest


@pytest.mark.ui
@pytest.mark.gui
@pytest.mark.skipif(sys.platform != 'win32', reason='Requires native Windows OpenGL')
def test_texture_upload_and_fallback_preserve_geometry(tmp_path):
    if find_spec("pyqtgraph") is None or find_spec("OpenGL") is None:
        pytest.skip("GUI/OpenGL dependencies unavailable")
    env = dict(os.environ, QT_QPA_PLATFORM="windows:darkmode=0", QT_OPENGL="desktop")
    for key in ("APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
        location = tmp_path / key
        location.mkdir()
        env[key] = str(location)
    code = textwrap.dedent(r'''
        import numpy as np
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication
        import pyqtgraph.opengl as gl
        from ui.widgets.trajectory_3d_view import _register_terrain_shader, _TERRAIN_SHADER
        from ui.textured_surface import make_textured_surface, release_surface_texture

        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        app = QApplication([])
        view = gl.GLViewWidget()
        view.resize(440, 440)
        view.setBackgroundColor("black")
        view.setCameraPosition(distance=4, elevation=80, azimuth=30)
        x = y = np.array([-1., 1.])
        z = np.zeros((2, 2))
        uv = np.array([[[0., 0.], [0., 1.]], [[1., 0.], [1., 1.]]])
        image = np.full((16, 16, 3), [230, 10, 10], dtype=np.uint8)
        fallback = np.full((2, 2, 4), [10, 10, 230, 255], dtype=np.uint8)
        _register_terrain_shader()
        surface = make_textured_surface(gl=gl, x=x, y=y, z=z, uv=uv, image=image,
            fallback_colors=fallback, fallback_shader=_TERRAIN_SHADER)
        view.addItem(surface)
        view.show()
        app.processEvents()
        assert view.isValid()
        # Qt and PyOpenGL must use the same desktop context; check this
        # before drawing a textured surface so driver failures are explicit.
        from OpenGL import GL
        view.makeCurrent()
        try:
            version = GL.glGetString(GL.GL_VERSION)
            assert version, "No current desktop OpenGL context"
            print("OpenGL:", version, GL.glGetString(GL.GL_RENDERER), flush=True)
            GL.glClearColor(0., 0., 0., 1.)
        finally:
            view.doneCurrent()
        frame = view.grabFramebuffer()
        assert surface._image_texture is not None and not surface._image_disabled and surface._image_texture.isCreated()
        center = frame.pixelColor(frame.width()//2, frame.height()//2)
        assert center.red() > center.blue() + 30, center.name()
        vertices = surface._vertexes.copy()
        view.makeCurrent()
        surface._use_fallback()
        view.doneCurrent()
        app.processEvents()
        frame = view.grabFramebuffer()
        center = frame.pixelColor(frame.width()//2, frame.height()//2)
        assert center.blue() > center.red() + 30, center.name()
        np.testing.assert_array_equal(surface._vertexes, vertices)
        assert surface._image_texture is None
        release_surface_texture(view, surface)
        view.removeItem(surface)
        view.close()
        app.processEvents()
    ''')
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, (result.stdout + result.stderr)[-6000:]
