"""C 扫预览：分层深度换算 / gprMax 几何解析 / 幅值网格 / 空间页 UI。

覆盖四层：
1. ``mygpr.domain.spatial.depth_axis``：空气段双程时间扣除后按地下 εr 换算；
2. ``core.gprmax_hdf5._parse_input_text``：从 ``#box``/``#rx`` 推地表与天线高度；
3. ``mygpr.application.grid.service.cscan_amplitude_preview``：RMS/峰值幅值网格；
4. ``ui.pages.spatial_cscan``：C 扫段控制行显隐、payload 落地与清空。
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from mygpr.application.grid.service import cscan_amplitude_preview
from mygpr.domain.grid.errors import GridAnalysisError
from mygpr.domain.spatial.depth_axis import (
    SPEED_OF_LIGHT_M_PER_NS,
    air_two_way_time_ns,
    depth_to_time_layered,
    time_to_depth_layered,
)
from mygpr.domain.spatial.models import SpatialTrack, SpatialTrackPoint

_MODEL_2D_IN = """\
#title: 2D GPR forward model - 100MHz dipole over soil
#domain: 14.0 8.0 inf
#dx_dy_dz: 0.025 0.025 0.025
#time_window: 130e-9
#material: 6 0.001 1 0 soil
#waveform: ricker 1 100e6 my_ricker
#hertzian_dipole: z 6.8 7.05 inf my_ricker
#rx: 7.2 7.05 inf
#box: 0 0 0 14.0 7.0 inf soil
#box: 6.75 1.5 0 7.25 2.0 inf pec
"""

_GPU_IN = """\
#domain: 10.0 10.0 inf
#material: 6.0 0.01 1.0 0.0 soil
#hertzian_dipole: z 5.0 7.6 inf ricker100
#rx: 5.0 7.6 inf gpr_rx Ez
#box: 0.0 0.0 0.0 10.0 7.5 inf soil
#box: 4.75 2.5 0.0 5.25 3.0 inf pec
"""


class TestLayeredDepth:
    def test_air_two_way_time_uses_light_speed(self) -> None:
        t = air_two_way_time_ns(0.1)
        assert t == pytest.approx(2 * 0.1 / SPEED_OF_LIGHT_M_PER_NS, rel=1e-6)

    def test_air_segment_clamped_to_zero(self) -> None:
        t_air = air_two_way_time_ns(0.1)
        depth = time_to_depth_layered(
            [0.0, t_air * 0.5], air_two_way_time_ns=t_air)
        assert depth.tolist() == [0.0, 0.0]

    def test_depth_zero_at_air_time(self) -> None:
        t_air = air_two_way_time_ns(0.1)
        depth = time_to_depth_layered(
            [t_air], dielectric_constant=9.0, air_two_way_time_ns=t_air)
        assert depth[0] == pytest.approx(0.0, abs=1e-6)

    def test_ground_depth_after_subtracting_air(self) -> None:
        t_air = air_two_way_time_ns(0.1)
        depth = time_to_depth_layered(
            [t_air + 10.0], dielectric_constant=9.0, air_two_way_time_ns=t_air)
        expected = 10.0 * SPEED_OF_LIGHT_M_PER_NS / (2 * 3.0)
        assert depth[0] == pytest.approx(expected, rel=1e-5)

    def test_zero_air_time_matches_single_eps(self) -> None:
        times = np.array([0.0, 50.0, 100.0])
        layered = time_to_depth_layered(
            times, dielectric_constant=9.0, air_two_way_time_ns=0.0)
        single = times * SPEED_OF_LIGHT_M_PER_NS / (2 * 3.0)
        np.testing.assert_allclose(layered, single, rtol=1e-5)

    def test_invalid_height_is_zero(self) -> None:
        assert air_two_way_time_ns(float('nan')) == 0.0
        assert air_two_way_time_ns(-1.0) == 0.0

    def test_depth_to_time_is_inverse_of_time_to_depth(self) -> None:
        depths = np.array([0.0, 0.5, 2.0, 5.0])
        t_air = air_two_way_time_ns(0.1)
        times = depth_to_time_layered(
            depths, dielectric_constant=9.0, air_two_way_time_ns=t_air)
        back = time_to_depth_layered(
            times, dielectric_constant=9.0, air_two_way_time_ns=t_air)
        np.testing.assert_allclose(back, depths, atol=1e-4)

    def test_depth_to_time_maps_surface_to_air_time(self) -> None:
        t_air = air_two_way_time_ns(0.1)
        times = depth_to_time_layered(
            [0.0], dielectric_constant=9.0, air_two_way_time_ns=t_air)
        assert times[0] == pytest.approx(t_air, abs=1e-4)


class TestGprmaxGeometry:
    def test_parses_surface_and_antenna_height(self) -> None:
        from pathlib import Path

        from core.gprmax_hdf5 import _parse_input_text

        info = _parse_input_text(_MODEL_2D_IN, Path('model_2d_100MHz.in'))
        assert info['ground_surface_y_m'] == pytest.approx(7.0)
        assert info['antenna_height_m'] == pytest.approx(0.05)
        assert info['ground_relative_permittivity'] == pytest.approx(6.0)
        assert info['materials'] == {'soil': 6.0}
        assert info['relative_permittivity'] == pytest.approx(6.0)

    def test_parses_gpu_variant_geometry(self) -> None:
        from pathlib import Path

        from core.gprmax_hdf5 import _parse_input_text

        info = _parse_input_text(_GPU_IN, Path('gpr_2d_soil_pec.in'))
        assert info['ground_surface_y_m'] == pytest.approx(7.5)
        assert info['antenna_height_m'] == pytest.approx(0.1)

    def test_missing_geometry_stays_unknown(self) -> None:
        from pathlib import Path

        from core.gprmax_hdf5 import _parse_input_text

        info = _parse_input_text('#time_window: 100e-9\n', Path('bare.in'))
        assert 'ground_surface_y_m' not in info
        assert 'antenna_height_m' not in info


class TestCScanService:
    def test_payload_contract(self, tmp_path) -> None:
        from mygpr.interfaces.backend import MyGPRBackend

        from tests.test_grid_clustering import _create_grouped_project

        backend = MyGPRBackend.create_default(max_workers=1)
        try:
            project_id, line_ids = _create_grouped_project(
                backend, tmp_path, 'cscan-contract')
            payload = backend.cscan_amplitude_preview(
                project_id, line_ids, cell_size_m=2.0,
                ground_relative_permittivity=9.0, antenna_height_m=0.1)
            assert payload['attribute'] == 'cscan_amplitude'
            assert payload['metric'] == 'rms'
            matrix = payload['matrix']
            assert matrix.shape == (payload['nrows'], payload['ncols'])
            assert payload['valid_count'] >= 2
            assert payload['depth_min_m'] >= 0.0
            assert payload['depth_max_m'] >= payload['depth_min_m']
            assert payload['antenna_height_m'] == pytest.approx(0.1)
        finally:
            backend.shutdown()

    def test_peak_not_below_rms(self, tmp_path) -> None:
        from mygpr.interfaces.backend import MyGPRBackend

        from tests.test_grid_clustering import _create_grouped_project

        backend = MyGPRBackend.create_default(max_workers=1)
        try:
            project_id, line_ids = _create_grouped_project(
                backend, tmp_path, 'cscan-metric')
            rms = backend.cscan_amplitude_preview(
                project_id, line_ids, cell_size_m=2.0, metric='rms')
            peak = backend.cscan_amplitude_preview(
                project_id, line_ids, cell_size_m=2.0, metric='peak')
            assert peak['value_max'] >= rms['value_max']
        finally:
            backend.shutdown()

    def test_empty_lines_rejected(self, tmp_path) -> None:
        from mygpr.domain.grid.errors import GridAnalysisError
        from mygpr.interfaces.backend import MyGPRBackend

        from tests.test_grid_clustering import _create_grouped_project

        backend = MyGPRBackend.create_default(max_workers=1)
        try:
            project_id, _ = _create_grouped_project(
                backend, tmp_path, 'cscan-empty')
            with pytest.raises(GridAnalysisError):
                backend.cscan_amplitude_preview(project_id, [])
        finally:
            backend.shutdown()

    def test_inverted_window_rejected(self, tmp_path) -> None:
        from mygpr.domain.grid.errors import GridAnalysisError
        from mygpr.interfaces.backend import MyGPRBackend

        from tests.test_grid_clustering import _create_grouped_project

        backend = MyGPRBackend.create_default(max_workers=1)
        try:
            project_id, line_ids = _create_grouped_project(
                backend, tmp_path, 'cscan-window')
            with pytest.raises(GridAnalysisError):
                backend.cscan_amplitude_preview(
                    project_id, line_ids, time_start_ns=200.0,
                    time_end_ns=100.0)
        finally:
            backend.shutdown()


class _FakeProjects:
    """C 扫单元测试用最小 ProjectService 替身（默认单测线 L01，2 道）。"""

    def __init__(self, *, antenna_height_m: float | None = None,
                 time_max_ns: float = 30.0, samples: int = 4,
                 ground_eps: float | None = None,
                 dataset_eps: float = 0.0,
                 line_meta: dict[str, dict] | None = None,
                 line_dataset_eps: dict[str, float] | None = None) -> None:
        metadata = {}
        if antenna_height_m is not None:
            metadata['model_antenna_height_m'] = antenna_height_m
        if ground_eps is not None:
            metadata['model_ground_relative_permittivity'] = ground_eps
        self._metadata = metadata
        self._line_meta = dict(line_meta or {})
        self._line_dataset_eps = dict(line_dataset_eps or {})
        self._dataset_eps = dataset_eps
        self._time_max_ns = time_max_ns
        line_ids = list(self._line_meta) or ['L01']
        self._tracks = tuple(
            SpatialTrack(line_id, 'line', (
                SpatialTrackPoint(0, 0.0, 0.0),
                SpatialTrackPoint(1, 1.0, 0.0),
            )) for line_id in line_ids)
        self._matrix = np.ones((samples, 2), dtype=np.float32)
        self._time = np.linspace(0.0, time_max_ns, samples, dtype=np.float32)

    def load_spatial_tracks(self, project_id):
        return self._tracks

    def get_dataset_info(self, project_id, line_id):
        metadata = self._line_meta.get(line_id, self._metadata)
        eps = self._line_dataset_eps.get(line_id, self._dataset_eps)
        return SimpleNamespace(
            metadata=metadata, time_window_ns=self._time_max_ns,
            dielectric_constant=eps)

    def read_dataset(self, project_id, line_id):
        return SimpleNamespace(
            data=self._matrix,
            header_info={'time_axis_ns': self._time},
        )


class TestAntennaHeightSource:
    def test_auto_reads_gprmax_metadata(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(antenna_height_m=0.08), 'P', ['L01'],
            cell_size_m=1.0, ground_relative_permittivity=9.0)
        assert payload['antenna_height_source'] == 'model'
        assert payload['antenna_height_m'] == pytest.approx(0.08)

    def test_manual_overrides_metadata(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(antenna_height_m=0.08), 'P', ['L01'],
            cell_size_m=1.0, antenna_height_m=0.2)
        assert payload['antenna_height_source'] == 'manual'
        assert payload['antenna_height_m'] == pytest.approx(0.2)

    def test_no_metadata_marks_none(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(), 'P', ['L01'], cell_size_m=1.0)
        assert payload['antenna_height_source'] == 'none'
        assert payload['antenna_height_m'] == 0.0

    def test_air_segment_affects_depth_range(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(), 'P', ['L01'], cell_size_m=1.0,
            antenna_height_m=0.15, ground_relative_permittivity=9.0,
            time_start_ns=0.0, time_end_ns=30.0)
        t_air = air_two_way_time_ns(0.15)
        expected = (30.0 - t_air) * SPEED_OF_LIGHT_M_PER_NS / 6.0
        assert payload['depth_max_m'] == pytest.approx(expected, rel=1e-4)


class TestPermittivitySource:
    def test_auto_prefers_model_ground_eps(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(ground_eps=6.0, dataset_eps=8.0), 'P', ['L01'],
            cell_size_m=1.0, time_start_ns=0.0, time_end_ns=30.0)
        assert payload['ground_relative_permittivity'] == pytest.approx(6.0)
        assert payload['ground_relative_permittivity_source'] == 'model'

    def test_auto_falls_back_to_dataset_eps(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(dataset_eps=12.0), 'P', ['L01'], cell_size_m=1.0)
        assert payload['ground_relative_permittivity'] == pytest.approx(12.0)
        assert payload['ground_relative_permittivity_source'] == 'dataset'

    def test_auto_falls_back_to_default_nine(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(), 'P', ['L01'], cell_size_m=1.0)
        assert payload['ground_relative_permittivity'] == pytest.approx(9.0)
        assert payload['ground_relative_permittivity_source'] == 'default'

    def test_manual_eps_overrides_model(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(ground_eps=6.0), 'P', ['L01'], cell_size_m=1.0,
            ground_relative_permittivity=7.5)
        assert payload['ground_relative_permittivity'] == pytest.approx(7.5)
        assert payload['ground_relative_permittivity_source'] == 'manual'

    def test_auto_eps_mismatch_rejected(self) -> None:
        projects = _FakeProjects(line_meta={
            'L01': {'model_ground_relative_permittivity': 6.0},
            'L02': {'model_ground_relative_permittivity': 9.0},
        })
        with pytest.raises(GridAnalysisError):
            cscan_amplitude_preview(
                projects, 'P', ['L01', 'L02'], cell_size_m=1.0)

    def test_auto_height_mismatch_rejected(self) -> None:
        projects = _FakeProjects(line_meta={
            'L01': {'model_antenna_height_m': 0.05},
            'L02': {'model_antenna_height_m': 0.10},
        })
        with pytest.raises(GridAnalysisError):
            cscan_amplitude_preview(
                projects, 'P', ['L01', 'L02'], cell_size_m=1.0)


class TestAutoDepth:
    def test_auto_depth_uses_deep_record_default_slice(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(time_max_ns=200.0, samples=201), 'P', ['L01'],
            cell_size_m=1.0, auto_depth=True)
        assert payload['depth_min_m'] == pytest.approx(1.75, abs=0.01)
        assert payload['depth_max_m'] == pytest.approx(2.25, abs=0.01)
        assert payload['depth_limit_m'] == pytest.approx(
            200.0 * SPEED_OF_LIGHT_M_PER_NS / 6.0, rel=1e-4)

    def test_auto_depth_adapts_to_short_record(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(time_max_ns=30.0, samples=31), 'P', ['L01'],
            cell_size_m=1.0, auto_depth=True)
        max_depth = 30.0 * SPEED_OF_LIGHT_M_PER_NS / 6.0
        half = max(0.01, max_depth * 0.15)
        assert payload['depth_min_m'] == pytest.approx(
            max_depth / 2.0 - half, abs=0.02)
        assert payload['depth_max_m'] == pytest.approx(
            max_depth / 2.0 + half, abs=0.02)
        assert payload['depth_max_m'] < max_depth

    def test_inactive_tracks_do_not_shrink_depth_range(self) -> None:
        projects = _FakeProjects(
            time_max_ns=700.0, samples=701, line_meta={'L01': {}, 'L02': {}})
        projects._tracks = (
            projects._tracks[0],
            SpatialTrack('L02', 'empty', ()),
        )
        original_info = projects.get_dataset_info

        def info(_project_id, line_id):
            item = original_info(_project_id, line_id)
            if line_id == 'L02':
                item.time_window_ns = 300.0
            return item

        projects.get_dataset_info = info
        payload = cscan_amplitude_preview(
            projects, 'P', ['L01', 'L02'], cell_size_m=1.0, auto_depth=True)
        assert payload['depth_limit_m'] == pytest.approx(
            700.0 * SPEED_OF_LIGHT_M_PER_NS / 6.0, rel=1e-4)

    def test_only_tracks_without_points_rejected(self) -> None:
        projects = _FakeProjects()
        projects._tracks = (SpatialTrack('L01', 'empty', ()),)
        with pytest.raises(GridAnalysisError):
            cscan_amplitude_preview(
                projects, 'P', ['L01'], cell_size_m=1.0)

    def test_auto_depth_uses_shallowest_selected_record(self) -> None:
        projects = _FakeProjects(
            time_max_ns=200.0, samples=201, line_meta={'L01': {}, 'L02': {}})
        projects.get_dataset_info = lambda p, line: SimpleNamespace(
            metadata={}, time_window_ns=30.0 if line == 'L02' else 200.0,
            dielectric_constant=9.0)
        payload = cscan_amplitude_preview(
            projects, 'P', ['L01', 'L02'], cell_size_m=1.0, auto_depth=True)
        assert payload['depth_max_m'] < 2.0


class TestDepthWindow:
    def test_depth_window_maps_to_time_window(self) -> None:
        payload = cscan_amplitude_preview(
            _FakeProjects(time_max_ns=200.0, samples=201), 'P', ['L01'],
            cell_size_m=1.0, depth_start_m=2.0, depth_end_m=4.0,
            ground_relative_permittivity=9.0)
        assert payload['time_start_ns'] == pytest.approx(40.03, abs=0.05)
        assert payload['time_end_ns'] == pytest.approx(80.06, abs=0.05)
        assert payload['depth_min_m'] == pytest.approx(2.0, abs=0.01)
        assert payload['depth_max_m'] == pytest.approx(4.0, abs=0.01)

    def test_depth_window_requires_both_bounds(self) -> None:
        with pytest.raises(GridAnalysisError):
            cscan_amplitude_preview(
                _FakeProjects(), 'P', ['L01'], cell_size_m=1.0,
                depth_start_m=2.0)

    def test_negative_depth_start_rejected(self) -> None:
        with pytest.raises(GridAnalysisError):
            cscan_amplitude_preview(
                _FakeProjects(), 'P', ['L01'], cell_size_m=1.0,
                depth_start_m=-1.0, depth_end_m=2.0)

    def test_depth_window_out_of_data_range_rejected(self) -> None:
        with pytest.raises(GridAnalysisError):
            cscan_amplitude_preview(
                _FakeProjects(time_max_ns=30.0, samples=4), 'P', ['L01'],
                cell_size_m=1.0, depth_start_m=20.0, depth_end_m=30.0)


def _payload():
    return {
        'matrix': np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        'x_origin_m': 0.0, 'y_origin_m': 0.0, 'cell_size_m': 1.0,
        'nrows': 2, 'ncols': 2, 'valid_count': 4,
        'attribute': 'cscan_amplitude', 'value_min': 1.0, 'value_max': 4.0,
        'metric': 'rms', 'time_start_ns': 0.0, 'time_end_ns': 100.0,
        'ground_relative_permittivity': 9.0,
        'ground_relative_permittivity_source': 'default',
        'air_relative_permittivity': 1.0,
        'antenna_height_m': 0.1, 'antenna_height_source': 'manual',
        'air_two_way_time_ns': 0.667,
        'depth_min_m': 0.0, 'depth_max_m': 5.0,
        'depth_limit_m': 5.0,
    }


@pytest.fixture
def spatial(qapp):
    pytest.importorskip('PyQt6')
    from ui.pages.spatial_page import SpatialPage

    page = SpatialPage()
    page.resize(1600, 950)
    page.show()
    _settle(qapp)
    yield page
    page.deleteLater()
    qapp.processEvents()


def _settle(qapp, wait_s: float = 0.25) -> None:
    end = time.perf_counter() + wait_s
    while time.perf_counter() < end:
        qapp.processEvents()


class TestCScanUi:
    def test_set_payload_populates_view(self, spatial) -> None:
        spatial.set_cscan_grid(_payload())
        assert spatial._cscan_view.value_range() == (1.0, 4.0)
        assert '时间' in spatial._cscan_depth_label.text()

    def test_set_grid_writes_slice_params_back(self, spatial) -> None:
        assert spatial._cscan_depth_spin.text() == '--'
        assert not spatial._cscan_depth_spin.isEnabled()
        assert not spatial._cscan_depth_slider.isEnabled()
        assert spatial._cscan_thickness_spin.value() == pytest.approx(0.25)
        spatial.set_cscan_grid(_payload())
        assert spatial._cscan_depth_slider.value() == 250
        assert spatial._cscan_depth_spin.value() == pytest.approx(2.5)
        assert spatial._cscan_depth_spin.isEnabled()
        assert spatial._cscan_depth_slider.isEnabled()
        assert spatial._cscan_thickness_spin.value() == pytest.approx(2.5)

    def test_slice_window_from_slider_center_and_half_thickness(
            self, spatial) -> None:
        spatial._configure_cscan_depth_slider(20.0, 2.0)
        assert spatial._cscan_depth_slider.value() == 200
        spatial._cscan_thickness_spin.setValue(0.25)
        window = spatial._cscan_slice_window()
        assert window is not None
        assert window[0] == pytest.approx(1.75)
        assert window[1] == pytest.approx(2.25)

    def test_slice_window_clamps_shallow_edge_to_surface(self, spatial) -> None:
        spatial._cscan_depth_center_m = 0.1
        spatial._cscan_thickness_spin.setValue(0.25)
        window = spatial._cscan_slice_window()
        assert window == pytest.approx((0.0, 0.35))

    def test_invalid_payload_clears(self, spatial) -> None:
        spatial.set_cscan_grid(_payload())
        spatial.set_cscan_grid({'matrix': None})
        assert spatial._cscan_view.value_range() is None
        assert spatial._cscan_depth_label.text() == '时间: --'

    def test_clear_resets_state(self, spatial) -> None:
        spatial.set_cscan_grid(_payload())
        spatial.clear_cscan_grid()
        assert spatial._cscan_view.value_range() is None
        assert spatial._cscan_payload_line_ids == []

    def test_row_visibility_follows_segment(self, spatial, qapp) -> None:
        assert not spatial._cscan_row_widget.isVisible()
        spatial._switch_view('cscan')
        _settle(qapp, 0.15)
        assert spatial._cscan_row_widget.isVisible()
        spatial._switch_view('planMap')
        _settle(qapp, 0.15)
        assert not spatial._cscan_row_widget.isVisible()

    def test_height_spin_zero_means_auto(self, spatial) -> None:
        assert spatial._cscan_antenna_height() is None
        spatial._cscan_height_spin.setValue(0.12)
        assert spatial._cscan_antenna_height() == pytest.approx(0.12)

    def test_depth_text_marks_manual_source(self, spatial) -> None:
        spatial.set_cscan_grid(_payload())
        assert 'h=0.10 m 手动' in spatial._cscan_depth_label.text()

    def test_depth_text_marks_model_source(self, spatial) -> None:
        payload = _payload()
        payload.update(
            {'antenna_height_m': 0.05, 'antenna_height_source': 'model'})
        text = spatial._cscan_info_text(payload)
        assert 'h=0.05 m .in' in text
        assert '时间: 0.0 – 100.0 ns' in text

    def test_depth_text_hides_none_height(self, spatial) -> None:
        payload = _payload()
        payload.update(
            {'antenna_height_m': 0.0, 'antenna_height_source': 'none'})
        text = spatial._cscan_info_text(payload)
        assert 'h=' not in text
        assert 'εr=9.0 默认' in text

    def test_eps_spin_zero_means_auto(self, spatial) -> None:
        assert spatial._cscan_ground_eps() is None
        spatial._cscan_eps_spin.setValue(6.0)
        assert spatial._cscan_ground_eps() == pytest.approx(6.0)

    def test_request_sends_none_eps_and_auto_depth(self, spatial) -> None:
        captured = []
        spatial.cscan_preview_requested.connect(
            lambda *args: captured.append(args))
        spatial._checked_tracks = lambda: [SimpleNamespace(line_id='L01')]
        spatial._request_cscan_preview()
        assert captured and captured[0][4] is None
        assert captured[0][-1] is True
        assert not spatial._cscan_refresh_btn.isEnabled()
        assert spatial._cscan_depth_label.text() == '计算中…'

    def test_failure_clears_old_grid_and_restores_button(self, spatial) -> None:
        spatial.set_cscan_grid(_payload())
        spatial.set_cscan_failed('薄片超出数据范围')
        assert spatial._cscan_view.value_range() is None
        assert '超出数据范围' in spatial._cscan_depth_label.text()
        assert spatial._cscan_refresh_btn.isEnabled()
        assert spatial._cscan_auto_depth_pending is False  # 保留用户/已回写参数
        assert spatial._cscan_depth_slider.isEnabled()
        assert spatial._cscan_depth_spin.isEnabled()

    def test_manual_slider_edit_disables_auto_depth(self, spatial) -> None:
        spatial._configure_cscan_depth_slider(20.0, 2.0)
        spatial._cscan_depth_slider.setValue(300)
        assert spatial._cscan_auto_depth_pending is False
        assert spatial._cscan_depth_spin.value() == pytest.approx(3.0)
        spatial.clear_cscan_grid()
        assert spatial._cscan_auto_depth_pending is True
        assert not spatial._cscan_depth_slider.isEnabled()
        assert not spatial._cscan_depth_spin.isEnabled()

    def test_manual_depth_input_syncs_slider_and_refreshes(
            self, spatial, qapp) -> None:
        captured = []
        spatial.cscan_preview_requested.connect(
            lambda *args: captured.append(args))
        spatial._switch_view('cscan')
        _settle(qapp, 0.15)
        spatial._checked_tracks = lambda: [SimpleNamespace(line_id='L01')]
        spatial._configure_cscan_depth_slider(20.0, 2.0)
        spin = spatial._cscan_depth_spin
        assert spin.keyboardTracking()
        from PyQt6.QtTest import QTest

        line_edit = spin.lineEdit()
        line_edit.setFocus()
        line_edit.selectAll()
        QTest.keyClicks(line_edit, '10.00')
        qapp.processEvents()
        assert spin.value() == pytest.approx(10.0)
        assert spatial._cscan_depth_slider.value() == 1000
        assert spatial._cscan_depth_center_m == pytest.approx(10.0)
        assert spatial._cscan_depth_timer.isActive()
        spin.editingFinished.emit()
        assert not spatial._cscan_depth_timer.isActive()
        assert captured
        assert captured[0][2] == pytest.approx(9.75)
        assert captured[0][3] == pytest.approx(10.25)
        assert captured[0][-1] is False

    def test_slider_drag_refreshes_on_release(self, spatial, qapp) -> None:
        captured = []
        spatial.cscan_preview_requested.connect(
            lambda *args: captured.append(args))
        spatial._switch_view('cscan')
        _settle(qapp, 0.15)
        spatial._checked_tracks = lambda: [SimpleNamespace(line_id='L01')]
        spatial._configure_cscan_depth_slider(20.0, 2.0)
        spatial._cscan_depth_slider.setValue(300)
        assert spatial._cscan_depth_spin.value() == pytest.approx(3.0)
        assert spatial._cscan_depth_timer.isActive()
        spatial._on_cscan_depth_slider_released()
        assert not spatial._cscan_depth_timer.isActive()
        assert captured
        assert captured[0][2] == pytest.approx(2.75)
        assert captured[0][3] == pytest.approx(3.25)
        assert captured[0][-1] is False

    def test_check_change_emits_cscan_invalidation(self, spatial) -> None:
        seen = []
        spatial.cscan_preview_invalidated.connect(lambda: seen.append(True))
        spatial._on_line_check_changed(None)
        assert seen == [True]

    def test_parameter_controls_are_wired_and_schedule_refresh(
            self, spatial, qapp) -> None:
        spatial._switch_view('cscan')
        _settle(qapp, 0.15)
        spatial._checked_tracks = lambda: [SimpleNamespace(line_id='L01')]
        spatial._configure_cscan_depth_slider(20.0, 2.0)
        for spin in (spatial._cscan_cell_spin, spatial._cscan_height_spin,
                     spatial._cscan_eps_spin, spatial._cscan_thickness_spin):
            assert spin.receivers(spin.valueChanged) >= 1
        for spin, value in ((spatial._cscan_eps_spin, 7.5),
                            (spatial._cscan_height_spin, 8.0),
                            (spatial._cscan_cell_spin, 0.5),
                            (spatial._cscan_thickness_spin, 0.5)):
            spatial._cscan_depth_timer.stop()
            spin.setValue(value)
            assert spatial._cscan_depth_timer.isActive(), (
                f'{spin} 改动后应安排 C 扫防抖刷新')
        from qfluentwidgets import ComboBox

        assert isinstance(spatial._cscan_metric_combo, ComboBox)
        assert spatial._cscan_metric_combo.receivers(
            spatial._cscan_metric_combo.currentIndexChanged) >= 1

    def test_spinboxes_use_fluent_style_with_visible_text_area(
            self, spatial, qapp) -> None:
        from qfluentwidgets import DoubleSpinBox, Slider

        spatial._switch_view('cscan')
        _settle(qapp, 0.15)
        spins = (spatial._cscan_depth_spin, spatial._cscan_thickness_spin,
                 spatial._cscan_cell_spin, spatial._cscan_height_spin,
                 spatial._cscan_eps_spin)
        for spin in spins:
            assert isinstance(spin, DoubleSpinBox)
            assert spin.lineEdit().width() >= 40
        assert isinstance(spatial._cscan_depth_slider, Slider)
        assert spatial._cscan_depth_spin.suffix() == ' m'
        assert spatial._cscan_thickness_spin.suffix() == ' m'
        assert spatial._cscan_cell_spin.suffix() == ' m'


class TestCScanControllerFence:
    @staticmethod
    def _controller(message: str | None = None):
        from ui.controllers.project_controller import ProjectController

        def preview(*args, **kwargs):
            if message is not None:
                raise ValueError(message)
            return {'matrix': np.ones((1, 1), dtype=np.float32)}

        pc = ProjectController()
        pc.set_backend(SimpleNamespace(backend=SimpleNamespace(
            cscan_amplitude_preview=preview)))
        pc._current = SimpleNamespace(project_id='P-001')
        return pc

    @staticmethod
    def _command(pc, generation: int):
        from ui.controllers.project_controller import _CScanPreviewCommand

        return _CScanPreviewCommand(
            pc, 'P-001', ['L01'], 1.0, 1.0, 2.0, None, 'rms', None,
            False, generation)

    def test_stale_result_discarded_after_invalidate(self, qapp) -> None:
        pc = self._controller()
        pc._cscan_preview_generation = 1
        got = []
        pc.cscan_preview_ready.connect(lambda payload, gen: got.append(gen))
        pc.invalidate_cscan_previews()
        self._command(pc, 1).execute()
        assert got == []

    def test_stale_failure_discarded_after_invalidate(self, qapp) -> None:
        pc = self._controller('旧请求失败')
        pc._cscan_preview_generation = 1
        got = []
        pc.cscan_preview_failed.connect(lambda msg, gen: got.append(msg))
        pc.invalidate_cscan_previews()
        self._command(pc, 1).execute()
        assert got == []

    def test_failure_reports_current_generation(self, qapp) -> None:
        pc = self._controller('薄片超出数据范围')
        pc._cscan_preview_generation = 3
        got = []
        pc.cscan_preview_failed.connect(lambda msg, gen: got.append((msg, gen)))
        self._command(pc, 3).execute()
        assert got == [('薄片超出数据范围', 3)]

    def test_result_from_other_project_discarded(self, qapp) -> None:
        pc = self._controller()
        pc._cscan_preview_generation = 1
        pc._current = SimpleNamespace(project_id='P-002')
        got = []
        pc.cscan_preview_ready.connect(lambda payload, gen: got.append(gen))
        self._command(pc, 1).execute()
        assert got == []

    def test_open_project_invalidates_cscan(self, qapp) -> None:
        from pathlib import Path

        from ui.controllers.project_controller import ProjectController

        pc = ProjectController()  # 无后端：上下文代数推进后命令不交付
        before = pc.cscan_preview_generation
        pc.open_project(str(Path('unused-project-root')))
        assert pc.cscan_preview_generation == before + 1
