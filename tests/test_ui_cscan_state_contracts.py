"""Synthetic presentation and lifecycle contracts; no imaging assertions."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.ui
def test_equal_epsilon_values_do_not_imply_equal_provenance():
    from ui.pages.spatial_cscan import _dielectric_display, _median_dielectric, _source_display_metadata

    labels = []
    for provenance in ('default', 'user_input', 'unknown'):
        info = SimpleNamespace(metadata={'dielectric_provenance': provenance},
                               time_window_ns=0, dielectric_constant=9.0)
        source = {'line': _source_display_metadata(info, (4, 5), 'raw', '')}
        value, fallback = _median_dielectric(source)
        assert value == 9.0
        labels.append(_dielectric_display(source, value, fallback))
    assert [key for key, _ in labels] == ['default', 'configured', 'unverified']
    assert len({label for _, label in labels}) == 3


@pytest.mark.ui
def test_cscan_metadata_does_not_claim_depth_or_mixed_physical_axes():
    from ui.pages.spatial_cscan import (
        _common_time_window_ns, _cscan_position_label, _source_display_metadata, cscan_axis_compatible,
    )

    def source(header):
        info = SimpleNamespace(metadata=header, time_window_ns=40, dielectric_constant=9)
        return _source_display_metadata(info, (5, 3), 'fixture', '')

    good = source({'time_axis_status': 'known', 'time_axis_ns': [0, 10, 20, 30, 40]})
    legacy = source({'time_axis_status': 'known'})
    assert good['axis_kind'] == legacy['axis_kind'] == 'time'
    assert _common_time_window_ns({'known': good}) == 40
    for header in ({}, {'time_axis_status': 'unknown', 'time_axis_ns': [0, 10, 20, 30, 40]},
                   {'time_axis_status': 'known', 'time_axis_ns': [0, 1, 2, 4, 5]},
                   {'is_depth': True}, {'is_elevation': True}):
        other = source(header)
        assert other['axis_kind'] != 'time'
        assert other['time_window_ns'] == 0
        assert not cscan_axis_compatible({'known': good, 'other': other})
    assert 'ns' in _cscan_position_label(.5, 20, 40)
    assert '20.0 m' not in _cscan_position_label(.5, 20, 40)
    assert '%' in _cscan_position_label(.5, 0, 0)


@pytest.mark.ui
@pytest.mark.gui
def test_empty_slice_keeps_source_cache_and_next_adjustment_reuses_it(monkeypatch):
    pytest.importorskip('qfluentwidgets')
    from ui.pages import spatial_cscan
    from ui.pages.spatial_page import SpatialPage

    source = {'line': np.zeros((2, 3))}
    history = []
    slider = SimpleNamespace(value=lambda: 50)
    switch = SimpleNamespace(isChecked=lambda: False)
    state = SimpleNamespace(
        _cscan_matrices=source, _cscan_meta={'line': {'axis_kind': 'index'}}, _cscan_env_cache={},
        _cscan_env_chk=switch, _cscan_norm_chk=switch, _cscan_smooth_chk=switch,
        _cscan_slider=slider, _cscan_window_spin=slider, _cscan_cell_spin=slider,
        _cscan_mode_combo=SimpleNamespace(currentData=lambda: 'rms'),
        _checked_tracks=lambda: [], _clear_cscan_display=lambda msg: history.append(('empty', msg)),
        set_cscan_grid=lambda payload: history.append(('render', payload)),
    )
    payloads = iter([None, {'fixture': 'valid'}])
    def stub_grid(_tracks, matrices, **_options):
        assert matrices is source
        return next(payloads)
    monkeypatch.setattr(spatial_cscan, 'build_cscan_grid', stub_grid)
    SpatialPage._recompute_cscan_slice(state)
    assert history[0][0] == 'empty' and state._cscan_matrices is source
    slider.value = lambda: 10
    SpatialPage._recompute_cscan_slice(state)
    assert history[1] == ('render', {'fixture': 'valid'})


@pytest.mark.ui
@pytest.mark.gui
def test_cscan_only_delivers_current_project_and_generation(qapp, monkeypatch):
    pytest.importorskip('qfluentwidgets')
    from PyQt6 import QtCore
    from ui.coordinator_processing import ProcessingChain
    from ui.pages import spatial_cscan

    tasks, delivered = [], []
    spatial = QtCore.QObject()
    spatial.set_cscan_matrices = lambda matrices, meta: delivered.append((matrices, meta))
    spatial.clear_cscan_grid = lambda: None
    pc = SimpleNamespace(current_project_id='A', _backend=lambda: object())
    co = SimpleNamespace(project_controller=pc, page=lambda _name: spatial,
                         require_project=lambda: True, infobar=lambda *_: None)
    fake_pool = SimpleNamespace(start=tasks.append)
    monkeypatch.setattr(QtCore, 'QThreadPool', SimpleNamespace(globalInstance=lambda: fake_pool))
    monkeypatch.setattr(spatial_cscan, 'read_cscan_sources', lambda *args, **kwargs: ({'fixture': 1}, {}))
    chain = ProcessingChain(co)

    chain.on_cscan_preview_requested(['line'])
    chain.invalidate_cscan_preview()
    tasks.pop().run()
    assert delivered == []

    chain.on_cscan_preview_requested(['line'])
    pc.current_project_id = 'B'
    tasks.pop().run()
    assert delivered == []

    chain.on_cscan_preview_requested(['line'])
    tasks.pop().run()
    assert delivered == [({'fixture': 1}, {})]
