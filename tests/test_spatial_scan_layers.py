"""Display-only fixtures for the opt-in 3D overlays. No terrain downloads."""
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest

# The ui.widgets package eagerly exports PyQt widgets. Exercise its standalone
# NumPy and CRS helpers in backend-only CI too, without importing that package.
_WIDGETS = Path(__file__).resolve().parents[1] / 'ui' / 'widgets'


def test_preview_is_bounded_detached_and_does_not_fill_holes():
    layers = run_path(str(_WIDGETS / 'relative_scan_layers.py'))
    _fences, _slice = layers['_fences'], layers['_slice']
    source = np.arange(1024 * 2048, dtype=np.float32).reshape(1024, 2048)
    source.flags.writeable = False
    xy = np.array([[0., 0.], [2., 1.]])
    mesh = _fences({'a': xy}, {'a': source}, {'a': .5}, True, .88)
    assert len(mesh.vertices) <= layers['_FENCE_BUDGET']
    np.testing.assert_allclose(mesh.vertices[[0, -1]], [[0, 0, 0], [2, 1, -.5]])
    assert not np.shares_memory(source, mesh.colors)
    grid = np.arange(12.).reshape(3, 4)
    grid[0, 0] = np.nan
    payload = dict(matrix=grid, cell_size_m=2., x_origin_m=51., y_origin_m=81.)
    lut = np.array([[255, 0, 0], [0, 255, 0]])
    mesh = _slice(payload, (50., 80.), .2, [0, 11], lut)
    assert len(mesh.faces) == 10 and 0 not in mesh.faces
    np.testing.assert_allclose(mesh.vertices[[0, -1]], [[1, 1, -.2], [7, -3, -.2]])
    np.testing.assert_allclose(mesh.colors[-1, :3], [0, 1, 0])
    assert _fences({'a': xy}, {'a': np.full((4, 4), np.nan)}, {'a': 1}, False, .9) is None


def _track(key, offset, crs='EPSG:3857'):
    points = [SimpleNamespace(x=5000 + i, y=4000 + offset, elevation_m=55.)
              for i in range(12)]
    return SimpleNamespace(line_id=key, name=key, points=points, coordinate_system=crs)


@pytest.fixture
def spatial(qapp, monkeypatch):
    from PyQt6.QtWidgets import QWidget
    from ui.pages.spatial_page import SpatialPage

    gl = pytest.importorskip('pyqtgraph.opengl')

    # Only replace the platform window. Use real GLMeshItem, MeshData and Qt events.
    class Host(QWidget):
        def __init__(self, parent):
            super().__init__(parent)
            self.items, self.opts = [], {}

        def addItem(self, item):
            self.items.append(item)

        def removeItem(self, item):
            self.items.remove(item)

        def setBackgroundColor(self, color):
            self.background = color

        def setCameraPosition(self, **kwargs):
            self.opts.update(kwargs)

    monkeypatch.setattr(gl, 'GLViewWidget', Host)
    page = SpatialPage()
    page.set_auto_prefetch_enabled(False)
    monkeypatch.setattr(page._3d_view, '_start_terrain_build', lambda: None)
    page.resize(1450, 900)
    page.show()
    page._switch_view('trajectory3d')
    try:
        yield page
    finally:
        page.shutdown()
        page.close()
        page.deleteLater()
        qapp.processEvents()


@pytest.mark.ui
@pytest.mark.gui
def test_five_controls_share_cscan_and_release_meshes(spatial, qapp):
    from PyQt6.QtCore import Qt

    page = spatial
    scene = page._3d_view
    layers = scene.scan_layers
    requests = []
    page.cscan_preview_requested.connect(lambda *args: requests.append(args))
    page.set_tracks([_track('a', 0), _track('b', 2)])
    qapp.processEvents()
    assert not requests
    assert not page._3d_slice_slider.isEnabled()
    assert not page._3d_fence_opacity_slider.isEnabled()
    page._3d_fence_switch.setChecked(True)
    page._3d_slice_switch.setChecked(True)
    assert len(requests) == 1 and requests[0][0] == ['a', 'b']
    assert page._3d_fence_opacity_slider.isEnabled()
    assert page._3d_slice_slider.isEnabled()
    raw = np.arange(120., dtype=float).reshape(10, 12) - 60
    raw.flags.writeable = False
    matrices = {'a': raw, 'b': 10 * raw}
    meta = {'a': {'axis_kind': 'time', 'time_window_ns': 50},
            'b': {'axis_kind': 'time', 'time_window_ns': 100}}
    page.set_cscan_matrices(matrices, meta)
    assert scene._scan_notice.isVisible()
    assert '不代表深度' in scene._scan_notice.text()
    assert layers.fence_item is not None and layers.slice_item is not None
    assert layers.fence_item in scene._gl_view.items and layers.slice_item in scene._gl_view.items
    assert len(scene._line_items) == 2
    shared = layers._fence_mesh.colors.copy()
    assert not np.allclose(shared[:120], shared[120:])
    np.testing.assert_allclose(shared[:, 3], .88)
    page._3d_shared_vmax_switch.setChecked(False)
    scaled = layers._fence_mesh.colors
    np.testing.assert_allclose(scaled[:120], scaled[120:])
    page._3d_fence_opacity_slider.setValue(46)
    np.testing.assert_allclose(layers.fence_item.opts['meshdata'].vertexColors()[:, 3], .46)
    assert page._3d_fence_opacity_label.text() == '46%'
    fence, curtain, plane = layers.fence_item, layers._fence_mesh, layers.slice_item
    page._3d_slice_slider.setValue(25)
    assert page._cscan_slider.value() == 25
    assert page._cscan_last_payload['slice_frac'] == .25
    assert layers.fence_item is fence and layers._fence_mesh is curtain
    assert layers.slice_item is plane
    np.testing.assert_allclose(plane.opts['meshdata'].vertexes()[:, 2], -.25)
    page._switch_view('cscanSlice')
    page._cscan_slider.setValue(35)
    assert page._3d_slice_slider.value() == 35
    assert page._3d_slice_label.text() == '35%'
    page._switch_view('trajectory3d')
    qapp.processEvents()
    np.testing.assert_allclose(layers.slice_item.opts['meshdata'].vertexes()[:, 2], -.35)
    assert layers._fence_mesh is curtain and len(requests) == 1
    page.set_cscan_grid({})
    assert layers.slice_item is None and layers.fence_item is fence
    page._3d_slice_slider.setValue(40)
    assert layers.slice_item is not None
    page._3d_fence_switch.setChecked(False)
    assert layers.fence_item is None and layers._fence_mesh is None
    assert layers.slice_item is not None
    page._3d_slice_switch.setChecked(False)
    assert scene._scan_notice.isHidden() and layers.slice_item is None
    assert len(scene._gl_view.items) == 3  # two original tracks and grid
    assert page._cscan_matrices['a'] is raw
    page._3d_fence_switch.setChecked(True)
    page._line_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert layers.fence_item is None and not page._cscan_matrices
    assert len(requests) == 2 and requests[-1][0] == ['a']
    page.set_cscan_matrices({'a': raw})
    assert layers.fence_item is not None
    page.clear_cscan_grid()
    assert layers.fence_item is None and layers._fence_mesh is None


@pytest.mark.ui
@pytest.mark.gui
def test_public_gui_sample_is_relative_and_axis_mismatch_clears(spatial):
    page = spatial
    scene = page._3d_view
    sample = Path(__file__).resolve().parents[1] / 'sample_data' / 'gui_sidecar_all_data_main.csv'
    # Use only the sample's display values and synthetic paths, never measurements.
    values = np.loadtxt(sample, skiprows=4, delimiter=',', usecols=3).reshape(12, 10).T
    page.set_tracks([_track('a', 0), _track('b', 2)])
    page._3d_fence_switch.setChecked(True)
    page._3d_slice_switch.setChecked(True)
    data = {'a': values, 'b': values[:, ::-1]}
    page.set_cscan_matrices(data)
    assert scene.scan_layers.fence_item is not None
    assert scene.scan_layers.slice_item is not None
    assert '相对层位示意' in scene._scan_notice.text()
    page.set_cscan_matrices(data, {'a': {'axis_kind': 'index'}, 'b': {'axis_kind': 'time'}})
    assert scene.scan_layers.fence_item is None and scene.scan_layers.slice_item is None
    assert '不兼容' in scene._scan_notice.text()
    page.set_tracks([_track('a', 0, '')])
    page.set_cscan_matrices({'a': values})
    assert scene.scan_layers.fence_item is not None
    assert scene.scan_layers.slice_item is None
    assert '坐标不兼容' in scene._scan_notice.text()
    # Same ID, sample count and elevation, but a new coordinate frame.
    page.set_tracks([_track('a', 0, 'EPSG:3857')])
    page.set_cscan_matrices({'a': values})
    assert scene.scan_grid_compatible and scene.scan_layers.slice_item is not None
    page.set_cscan_matrices({})
    assert scene.scan_layers.fence_item is None and scene.scan_layers.slice_item is None
    assert page._cscan_last_payload is None
    page.set_tracks([])
    assert scene.scan_layers.fence_item is None and not scene._track_data


@pytest.mark.ui
@pytest.mark.gui
def test_empty_tracks_are_unchecked_ignored_and_nonblocking(spatial, qapp):
    from PyQt6.QtCore import Qt

    page = spatial
    scene = page._3d_view
    empty = _track('empty', 0, 'EPSG:4326')
    empty.points = []
    tracks = [_track('a', 0), empty, _track('b', 2)]
    page.set_tracks(tracks)
    qapp.processEvents()

    checked = Qt.CheckState.Checked
    assert [page._line_list.item(i).checkState() for i in range(3)] == [
        checked, Qt.CheckState.Unchecked, checked]
    assert [track.line_id for track in page._checked_tracks()] == ['a', 'b']

    # Explicit user selection is preserved on refresh, but never blocks other tracks.
    page._line_list.item(1).setCheckState(checked)
    qapp.processEvents()
    page.set_tracks([_track('a', 0), empty, _track('b', 2)])
    qapp.processEvents()
    assert page._line_list.item(1).checkState() == checked
    assert not scene._scan_frame_error
    assert [line_id for line_id, _, _ in scene._track_data] == ['a', 'b']

    page._3d_fence_switch.setChecked(True)
    raw = np.arange(120., dtype=float).reshape(10, 12) - 60
    page.set_cscan_matrices({'a': raw, 'b': raw})
    assert scene.scan_layers.fence_item is not None
    notice = scene._scan_notice.text()
    assert '忽略了 1 条无定位轨迹' in notice
    assert '轨迹坐标系不一致' not in notice


@pytest.mark.ui
@pytest.mark.gui
def test_overlay_rejection_reasons_are_distinct(spatial):
    page = spatial
    scene = page._3d_view
    invalid = _track('invalid', 0)
    invalid.points[0].x = np.nan
    page.set_tracks([_track('a', 0), invalid])
    page._3d_fence_switch.setChecked(True)
    raw = np.arange(120., dtype=float).reshape(10, 12)
    page.set_cscan_matrices({'a': raw, 'invalid': raw})
    assert scene.scan_layers.fence_item is None
    notice = scene._scan_notice.text()
    assert '轨迹坐标包含无效值' in notice
    assert '轨迹坐标系不一致' not in notice

    page.set_tracks([_track('a', 0, 'EPSG:3857'), _track('b', 2, 'EPSG:4524')])
    page.set_cscan_matrices({'a': raw, 'b': raw})
    assert scene.scan_layers.fence_item is None
    notice = scene._scan_notice.text()
    assert '轨迹坐标系不一致' in notice
    assert '轨迹坐标包含无效值' not in notice


def test_only_known_projected_metre_grids_are_eligible():
    is_metric_grid = run_path(str(_WIDGETS / 'proj_safe.py'))['is_metric_grid']

    assert is_metric_grid(3857)
    assert not is_metric_grid(4326)
    assert not is_metric_grid(4490)
    assert not is_metric_grid(2263)  # US survey feet
    assert not is_metric_grid(9999999)


@pytest.mark.ui
@pytest.mark.gui
def test_drag_updates_once_and_cannot_seek_a_replacement_source(spatial, qapp, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QSignalSpy
    from PyQt6.QtWidgets import QApplication

    page = spatial
    page.set_tracks([_track('a', 0)])
    page._3d_slice_switch.setChecked(True)
    page.set_cscan_matrices({'a': np.arange(120.).reshape(10, 12)})
    changes = QSignalSpy(page._cscan_slider.valueChanged)
    monkeypatch.setattr(QApplication, 'mouseButtons', lambda: Qt.MouseButton.LeftButton)
    for level in (20, 30, 40):
        page._3d_slice_slider.setValue(level)
    assert len(changes) == 0 and page._3d_slice_label.text() == '40%'
    # A busy event loop can leave an expired timer pending after a fixed wait.
    assert page._scan_seek_timer.isActive() and page._scan_seek_timer.isSingleShot()
    assert changes.wait(1000)
    assert len(changes) == 1 and changes[0] == [40]
    assert not page._scan_seek_timer.isActive()
    page._3d_slice_slider.setValue(80)
    assert page._scan_seek_timer.isActive()
    page.clear_cscan_grid()
    assert not page._scan_seek_timer.isActive()
    assert page._3d_slice_slider.value() == page._cscan_slider.value() == 40
    assert not page._3d_view.scan_layers.slice_item
    page.shutdown()
    qapp.processEvents()
    assert page._cscan_pending_key is None
    assert len(changes) == 1

@pytest.mark.ui
@pytest.mark.gui
def test_async_slice_does_not_display_previous_mesh(spatial, qapp, monkeypatch):
    import time
    from threading import Event
    from ui.pages import spatial_cscan

    page = spatial
    scene = page._3d_view
    started, release = Event(), Event()
    data = {"a": np.ones((512, 12), dtype=np.float32),
            "b": np.ones((512, 12), dtype=np.float32)}
    meta = {key: {"axis_kind": "time", "time_window_ns": 100} for key in data}

    def display(_tracks, _matrices, **options):
        frac = options["slice_frac"]
        if frac > 0.6:
            started.set()
            release.wait(5)
        return {"matrix": np.arange(4).reshape(2, 2) + frac,
                "x_origin_m": 5000., "y_origin_m": 4000., "cell_size_m": 1.,
                "position_label": str(frac), "attribute": "UI fixture",
                "slice_frac": frac}

    def wait_for(pred, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            qapp.processEvents()
            if pred():
                return True
            time.sleep(.01)
        return False

    monkeypatch.setattr(spatial_cscan, "build_cscan_grid", display)
    try:
        page.set_tracks([_track("a", 0), _track("b", 2)])
        page._3d_slice_switch.setChecked(True)
        page._cscan_slider.setValue(20)
        page.set_cscan_matrices(data, meta)
        assert wait_for(lambda: scene.scan_layers.slice_item is not None)
        assert page._cscan_last_payload["slice_frac"] == 0.2
        page._cscan_slider.setValue(80)
        assert wait_for(started.is_set)
        assert scene.scan_layers.slice_item is None
        assert "80%" in scene._scan_notice.text()
        release.set()
        assert wait_for(lambda: scene.scan_layers.slice_item is not None)
        assert page._cscan_last_payload["slice_frac"] == 0.8
    finally:
        release.set()
