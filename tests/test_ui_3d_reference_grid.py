"""Regression for reference-grid paint order and theme."""
import pytest


@pytest.mark.ui
@pytest.mark.gui
def test_reference_grid_never_occludes_tracks_and_follows_theme(qapp, monkeypatch):
    """Use real grid geometry without requiring a window-system GL context."""
    from PyQt6.QtWidgets import QWidget
    from ui.design_tokens import color
    from ui.widgets.trajectory_3d_view import Trajectory3DView

    gl = pytest.importorskip("pyqtgraph.opengl")
    from OpenGL.GL import GL_DEPTH_TEST
    from pyqtgraph.opengl.GLGraphicsItem import GLOptions

    class Host(QWidget):
        def setBackgroundColor(self, value):
            self.background = value

        def addItem(self, item):
            self.grid = item

    make_grid = gl.GLGridItem
    options = {}

    def create_grid(**kwargs):
        options.update(kwargs.get("glOptions", {}))
        return make_grid(**kwargs)

    monkeypatch.setattr(gl, 'GLViewWidget', Host)
    monkeypatch.setattr(gl, 'GLGridItem', create_grid)
    view = Trajectory3DView()
    try:
        view.apply_theme(True)
        assert view._ensure_gl_view()
        grid = view._gl_view.grid
        assert grid.depthValue() < 0
        assert options[GL_DEPTH_TEST] is False
        assert GLOptions['translucent'][GL_DEPTH_TEST] is True
        assert view._gl_view.background == color('plot_background', True)
        assert grid.color().name() == color('plot_foreground', True)
        view.apply_theme(False)
        assert view._gl_view.grid is grid
        assert grid.color().name() == color('plot_foreground', False)
        assert view._gl_view.background == color('plot_background', False)
    finally:
        view.shutdown()
        view.deleteLater()
