"""Native GL checks on a synthetic regular surface only."""
import os
import subprocess
import sys
import textwrap
from importlib.util import find_spec

import pytest


@pytest.mark.ui
@pytest.mark.gui
@pytest.mark.skipif(
    sys.platform != 'win32' and os.environ.get('MYGPR_NATIVE_GL_TEST') != '1',
    reason='Native GL runs on Windows or in the dedicated Xvfb job',
)
def test_texture_upload_and_fallback_preserve_geometry(tmp_path):
    if find_spec("pyqtgraph") is None or find_spec("OpenGL") is None:
        if os.environ.get("MYGPR_NATIVE_GL_TEST") == "1":
            pytest.fail("Dedicated native GL job lacks dependencies")
        pytest.skip("GUI/OpenGL dependencies unavailable")
    platform = "windows:darkmode=0" if sys.platform == "win32" else "xcb"
    env = dict(os.environ, QT_QPA_PLATFORM=platform, QT_OPENGL="desktop")
    for key in ("APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
        location = tmp_path / key
        location.mkdir()
        env[key] = str(location)
    code = textwrap.dedent(r'''
        import os
        import sys
        import numpy as np
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QOpenGLContext, QOffscreenSurface
        from PyQt6.QtWidgets import QApplication
        import pyqtgraph.opengl as gl
        from ui.widgets.trajectory_3d_view import _register_terrain_shader, _TERRAIN_SHADER
        from ui.textured_surface import (make_textured_surface, release_surface_texture,
                                        add_image_atlas, create_surface)

        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        app = QApplication([])
        # Hosted Windows runners can expose only Microsoft's OpenGL 1.1.
        # Prove that limitation before opening the widget (which would crash).
        # On the dedicated Linux GL run and actual desktop, do not skip.
        from OpenGL import GL
        if sys.platform == "win32" and os.getenv("GITHUB_ACTIONS") == "true":
            probe = QOpenGLContext()
            assert probe.create()
            probe_surface = QOffscreenSurface()
            probe_surface.setFormat(probe.format())
            probe_surface.create()
            assert probe.makeCurrent(probe_surface)
            version = GL.glGetString(GL.GL_VERSION)
            probe.doneCurrent()
            if version and version.startswith(b"1.1"):
                print("HOSTED_WINDOWS_GL_1_1:", version, flush=True)
                sys.exit(77)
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

        # Non-square synthetic atlas: check the actual production UV transpose,
        # including a distinctive patch crossing a tile boundary.
        from PyQt6.QtGui import QVector4D
        view.setCameraPosition(distance=4, elevation=90, azimuth=-90)
        x = np.linspace(-1., 1., 5)
        y = np.linspace(-.7, .7, 3)
        z = np.zeros((x.size, y.size))
        px, py = np.meshgrid(np.linspace(0., 512., x.size),
                             np.linspace(0., 256., y.size))
        raster = np.zeros((256, 512, 3), dtype=np.uint8)
        raster[:128, :256] = [230, 15, 15]
        raster[:128, 256:] = [15, 230, 15]
        raster[128:, :256] = [15, 15, 230]
        raster[128:, 256:] = [230, 230, 15]
        raster[100:156, 220:292] = [230, 15, 230]
        tiles = {(0, 0): raster[:, :256], (1, 0): raster[:, 256:]}
        colors = np.full((x.size, y.size, 4), [15, 230, 230, 255], dtype=np.uint8)
        payload = {}
        add_image_atlas(payload, tiles, (0, 1, 0, 0), px.ravel(), py.ravel(), px.shape)
        item = create_surface(gl, x, y, z, colors, payload, True, _TERRAIN_SHADER)
        view.addItem(item)
        app.processEvents()
        frame = view.grabFramebuffer()
        assert item._image_texture is not None and not item._image_disabled
        expected_vertices = item._vertexes.copy()

        def assert_pixel(u, v, high, low, framebuffer):
            clip = (view.currentProjection() * view.currentModelView()).map(
                QVector4D(float(x[0] + u*(x[-1]-x[0])),
                          float(y[0] + v*(y[-1]-y[0])), 0., 1.))
            xx = round((clip.x()/clip.w()+1)*.5*(framebuffer.width()-1))
            yy = round((1-clip.y()/clip.w())*.5*(framebuffer.height()-1))
            c = framebuffer.pixelColor(xx, yy)
            rgb = [c.red(), c.green(), c.blue()]
            assert min(rgb[i] for i in high) > max(rgb[i] for i in low) + 35, (u, v, rgb)

        for u, v, hi, lo in [
            (.2, .2, [0], [1, 2]), (.8, .2, [1], [0, 2]),
            (.2, .8, [2], [0, 1]), (.8, .8, [0, 1], [2]),
            (.5, .5, [0, 2], [1]),
        ]:
            assert_pixel(u, v, hi, lo, frame)

        release_surface_texture(view, item)
        assert item._image_texture is None
        view.removeItem(item)
        missing = {}
        add_image_atlas(missing, {(0,0): tiles[(0,0)]}, (0,1,0,0),
                        px.ravel(), py.ravel(), px.shape)
        assert "image_atlas" not in missing
        plain = create_surface(gl, x, y, z, colors, missing, True, _TERRAIN_SHADER)
        view.addItem(plain)
        app.processEvents()
        frame = view.grabFramebuffer()
        assert_pixel(.5, .5, [1, 2], [0], frame)
        np.testing.assert_array_equal(plain._vertexes, expected_vertices)
        view.removeItem(plain)
        restored = create_surface(gl, x, y, z, colors, payload, True, _TERRAIN_SHADER)
        view.addItem(restored)
        app.processEvents()
        frame = view.grabFramebuffer()
        assert_pixel(.2, .8, [2], [0, 1], frame)
        np.testing.assert_array_equal(restored._vertexes, expected_vertices)
        release_surface_texture(view, restored)
        view.removeItem(restored)
        view.close()
        app.processEvents()
    ''')
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            capture_output=True, text=True, timeout=40)
    if (result.returncode == 77 and sys.platform == "win32"
            and os.environ.get("GITHUB_ACTIONS") == "true"
            and "HOSTED_WINDOWS_GL_1_1:" in result.stdout):
        pytest.skip("Hosted Windows has desktop GL 1.1; real rendering is required by the Xvfb GL gate")
    assert result.returncode == 0, (result.stdout + result.stderr)[-6000:]
    print(result.stdout)
