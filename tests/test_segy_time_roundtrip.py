"""SEG-Y 2.1 sample times and coordinates survive export and reading."""
import struct

import numpy as np
import pytest

from core.gpr_vendor_readers import read_segy_fixed
from mygpr.application.project.segy_export import write_segy


@pytest.mark.parametrize('step_ns,start_ns', [(10.0, 100.0), (2000.0, 0.0)])
def test_segy_preserves_real_time_and_positions(tmp_path, step_ns, start_ns):
    matrix = np.arange(20, dtype=np.float32).reshape(5, 4)
    time = start_ns + np.arange(5) * step_ns
    distance = np.array([0, .25, 1.125, 3.])
    path = write_segy(tmp_path / 'result.sgy', matrix, time_axis_ns=time, trace_positions=distance)
    raw = path.read_bytes()
    assert raw[3500:3502] == bytes((2, 1))
    assert struct.unpack_from('>d', raw, 3272)[0] == pytest.approx(step_ns / 1000)
    assert struct.unpack_from('>H', raw, 3502)[0] == 1
    result = read_segy_fixed(path)
    np.testing.assert_array_equal(result['data'], matrix)
    np.testing.assert_allclose(result['header_info']['time_axis_ns'], time, atol=1e-9)
    np.testing.assert_allclose(result['header_info']['distance_axis_m'], distance, atol=1e-9)
    assert result['header_info']['sample_interval_us'] == pytest.approx(step_ns / 1000)
    assert result['header_info']['trace_interval_m'] == 0.  # Nonuniform stations remain explicit.


def test_segy_rejects_unrepresentable_time_axis_before_writing(tmp_path):
    for axis in ([0., 10., 21.], [1., 11., 21.]):
        path = tmp_path / 'invalid.sgy'
        with pytest.raises(ValueError, match='时间|时基'):
            write_segy(path, np.ones((3, 2)), time_axis_ns=axis)
        assert not path.exists()


def test_public_artifact_export_uses_saved_cropped_time_axis(tmp_path):
    from mygpr.domain.processing.models import PipelineDefinition, PipelineStep
    from mygpr.interfaces.backend import MyGPRBackend
    backend = MyGPRBackend.create_default(max_workers=1)
    try:
        project = backend.projects.create_project(tmp_path / 'project', name='SEG-Y')
        matrix = np.arange(20 * 4, dtype=np.float32).reshape(20, 4)
        backend.projects.save_line_dataset(project.project_id, 'L01', matrix,
                                           length_m=3.0, time_window_ns=200.0)
        artifact = backend.project_processing.execute_pipeline(project.project_id, 'L01',
            PipelineDefinition(steps=(PipelineStep('time_cut', {
                'mode': 'keep_range', 'time_start_ns': 100., 'time_end_ns': 200.}),)))
        source = backend.projects.read_artifact_dataset(project.project_id, 'L01', artifact.artifact_id)
        path = backend.projects.export_artifact_segy(project.project_id, 'L01', artifact.artifact_id,
                                                     tmp_path / 'crop.sgy')
        result = read_segy_fixed(path)
        np.testing.assert_array_equal(result['data'], source.data)
        np.testing.assert_allclose(result['header_info']['time_axis_ns'], source.header_info['time_axis_ns'])
        np.testing.assert_allclose(result['header_info']['distance_axis_m'], source.header_info['distance_axis_m'])
    finally:
        backend.shutdown()


def test_float32_gpr_time_axis_is_not_mistaken_for_nonuniform(tmp_path):
    axis = np.linspace(0, 900, 501, dtype=np.float32)
    matrix = np.ones((501, 2), dtype=np.float32)
    path = write_segy(tmp_path / 'gpr.sgy', matrix, time_axis_ns=axis)
    result = read_segy_fixed(path)
    np.testing.assert_allclose(result['header_info']['time_axis_ns'], axis, rtol=0, atol=0.00004)


def test_float32_millimetre_coordinates_roundtrip_without_rounding_arbitrary_values(tmp_path):
    axis = np.array([0., 10., 20.], dtype=np.float32)
    coords = np.array([10.1, 10.2], dtype=np.float32)
    path = write_segy(tmp_path / 'coords.sgy', np.ones((3, 2)), time_axis_ns=axis, trace_positions=coords)
    np.testing.assert_array_equal(read_segy_fixed(path)['header_info']['distance_axis_m'].astype('float32'), coords)
    with pytest.raises(ValueError, match='坐标'):
        write_segy(tmp_path / 'invalid.sgy', np.ones((3, 2)), time_axis_ns=axis,
                   trace_positions=np.array([10.1004, 10.2], dtype=np.float32))


def _external_profile(path, *, system=2, units=1, dt=2, scalar=-10):
    """SEG-Y rev 1 with per-trace sampling and no MyGPR text cards."""
    header = bytearray(b' ' * 3200 + bytes(400))
    for offset, value in ((3220, 3), (3224, 3), (3254, system), (3500, 256)):
        struct.pack_into('>H', header, offset, value)
    for i in range(3):
        trace = bytearray(240)
        struct.pack_into('>h', trace, 70, scalar)
        struct.pack_into('>iih', trace, 80, 100 + 10 * i, 0, units)
        struct.pack_into('>h', trace, 108, -1)
        struct.pack_into('>HH', trace, 114, 3, dt)
        struct.pack_into('>h', trace, 214, -10000)
        header.extend(trace + struct.pack('>hhh', i, i+1, i+2))
    path.write_bytes(header)
    return path


def test_external_segy_reads_trace_timing_and_converts_scaled_feet(tmp_path):
    from core.gpr_io import auto_load_data
    result = auto_load_data(_external_profile(tmp_path / 'us.segy'))
    info = result['header_info']
    np.testing.assert_array_equal(result['data'], [[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    np.testing.assert_array_equal(info['time_axis_ns'], [-100., 1900., 3900.])
    assert info['sample_interval_us'] == 2.
    assert info['time_step_s'] == pytest.approx(2e-6)
    assert info['time_axis_status'] == 'known'
    assert info['total_time_ns'] == 6000.
    np.testing.assert_allclose(info['distance_axis_m'], [3.048, 3.3528, 3.6576])
    assert info['trace_interval_m'] == pytest.approx(.3048)


@pytest.mark.parametrize('system,units', [(0, 1), (1, 0), (1, 3)])
def test_segy_unknown_units_and_missing_interval_stay_unknown(tmp_path, system, units):
    result = read_segy_fixed(_external_profile(tmp_path / 'missing.sgy', system=system, units=units, dt=0))
    info = result['header_info']
    assert info['distance_axis_m'] is None
    assert info['distance_axis_status'] == info['time_axis_status'] == 'unknown'
    assert info['total_time_ns'] == info['time_step_s'] == info['trace_interval_m'] == 0
    assert info['time_cut_offset_ns'] == -100.
    np.testing.assert_array_equal(result['trace_metadata']['segy_group_x_raw'], [100, 110, 120])


@pytest.mark.parametrize('field', ['truncated', 'samples', 'interval', 'delay'])
def test_segy_cannot_silently_discard_or_retime_traces(tmp_path, field):
    from core.gpr_vendor_readers import GPRFormatReadError
    path = _external_profile(tmp_path / 'broken.sgy')
    content = bytearray(path.read_bytes())
    if field == 'truncated':
        content.pop()
    else:
        offset = {'samples': 114, 'interval': 116, 'delay': 108}[field]
        struct.pack_into('>h', content, 3600 + 246 + offset, 4)
    path.write_bytes(content)
    with pytest.raises(GPRFormatReadError, match='SEG-Y'):
        read_segy_fixed(path)


@pytest.mark.parametrize('endpoint', [True, False])
def test_public_segy_export_after_reopen_keeps_axis_convention_and_descending_positions(tmp_path, endpoint):
    from core.gpr_data_model import GPRDataSet
    from core.gpr_io import auto_load_data
    from mygpr.domain.processing.models import PipelineDefinition, PipelineStep
    from mygpr.interfaces.backend import MyGPRBackend

    window = 70. if endpoint else 80.
    source = GPRDataSet.from_matrix('L01', np.arange(32).reshape(8, 4), time_window_ns=window,
                                    metadata={'time_axis_status': 'known', 'time_axis_endpoint': endpoint,
                                              'time_step_s': 1e-8, 'time_cut_offset_ns': 100.,
                                              'distance_axis_status': 'known'})
    source.time_axis_ns = np.arange(100, 180, 10, dtype=np.float32)
    source.distance_axis_m = np.array([1., .75, .5, .25], dtype=np.float32)
    src = source.save_npz(tmp_path / 'line.npz')
    backend = MyGPRBackend.create_default(max_workers=1)
    try:
        project = backend.projects.create_project(tmp_path / 'project', name='SEG-Y')
        pid = project.project_id
        backend.acquisition.import_line(pid, src, line_id='L01')
        art = backend.project_processing.execute_pipeline(pid, 'L01', PipelineDefinition(
            steps=(PipelineStep('dewow', {'window': 3}),)))
        backend.projects.close_project(pid)
        pid = backend.projects.open_project(project.root_path).project_id
        saved = backend.projects.read_artifact_dataset(pid, 'L01', art.artifact_id)
        path = backend.export_artifact_segy(pid, 'L01', art.artifact_id, tmp_path / 'result.sgy')
        result = auto_load_data(path)
        np.testing.assert_array_equal(result['data'], saved.data)
        info = result['header_info']
        np.testing.assert_array_equal(info['time_axis_ns'], source.time_axis_ns)
        np.testing.assert_array_equal(info['distance_axis_m'], source.distance_axis_m)
        assert info['total_time_ns'] == window
        assert info['time_axis_endpoint'] is endpoint
        assert info['time_step_s'] == pytest.approx(1e-8)
        assert info['trace_interval_m'] == .25
        assert info['line_id'] == 'L01'
        assert info['result_name'] == art.artifact_id
    finally:
        backend.shutdown()


def test_export_does_not_invent_positions_from_unscaled_trace_numbers(tmp_path):
    from mygpr.domain.processing.models import PipelineDefinition, PipelineStep
    from mygpr.interfaces.backend import MyGPRBackend

    backend = MyGPRBackend.create_default(max_workers=1)
    try:
        pid = backend.projects.create_project(tmp_path / 'project', name='SEG-Y').project_id
        backend.projects.save_line_dataset(pid, 'L01', np.arange(32).reshape(8, 4), time_window_ns=80.)
        art = backend.project_processing.execute_pipeline(pid, 'L01', PipelineDefinition(
            steps=(PipelineStep('dewow', {'window': 3}),)))
        path = backend.export_artifact_segy(pid, 'L01', art.artifact_id, tmp_path / 'result.sgy')
        assert read_segy_fixed(path)['header_info']['distance_axis_m'] is None
        assert struct.unpack_from('>H', path.read_bytes(), 3600 + 88)[0] == 0
    finally:
        backend.shutdown()


@pytest.mark.parametrize('copy_as_npz', [False, True])
def test_half_open_acquisition_export_uses_declared_interval_not_rounded_endpoint(tmp_path, copy_as_npz):
    from core.gpr_data_model import load_gpr_dataset
    from mygpr.domain.processing.models import PipelineDefinition, PipelineStep
    from mygpr.interfaces.backend import MyGPRBackend
    from tests.test_acquisition_hdf5_import import write_acquisition

    path = tmp_path / 'input.h5'
    write_acquisition(path, traces=4, samples=501, window=900.)
    if copy_as_npz:
        path = load_gpr_dataset(path).save_npz(tmp_path / 'input.npz')
    backend = MyGPRBackend.create_default(max_workers=1)
    try:
        pid = backend.projects.create_project(tmp_path / 'project', name='sampling').project_id
        job = backend.submit_line_import(pid, str(path), line_id='L01')
        result = backend.jobs.wait(job, timeout=30)
        assert result.status.value == 'completed', result.error_message
        art = backend.project_processing.execute_pipeline(pid, 'L01', PipelineDefinition(
            steps=(PipelineStep('dewow', {'window': 3}),)), save_intermediates=False)
        out = backend.export_artifact_segy(pid, 'L01', art.artifact_id, tmp_path / 'result.sgy')
        assert struct.unpack_from('>d', out.read_bytes(), 3272)[0] == pytest.approx(.9 / 501, rel=1e-14)
        header = read_segy_fixed(out)['header_info']
        assert header['total_time_ns'] == pytest.approx(900., rel=1e-14)
        np.testing.assert_allclose(header['time_axis_ns'], np.arange(501) * (900. / 501), rtol=1e-14)
        assert header['distance_axis_m'] is None
    finally:
        backend.shutdown()


@pytest.mark.parametrize("header", [{}, {"num_traces": 3}])
def test_saved_input_header_without_output_override_keeps_unknown_time(tmp_path, header):
    from mygpr.interfaces.backend import MyGPRBackend

    backend = MyGPRBackend.create_default(max_workers=1)
    try:
        pid = backend.projects.create_project(tmp_path / 'project', name='unscaled').project_id
        backend.projects.save_line_dataset(pid, 'L01', np.ones((8, 3)), time_window_ns=80.,
                                           metadata={'time_axis_status': 'unknown'})
        raw = backend.projects.read_dataset(pid, 'L01')
        art = backend.projects.save_processing_artifact(
            pid, 'L01', raw.data, name='copy', method_id='dewow', method_name='Dewow',
            params={"output_header": header}, pipeline=[], branch_id='L01:main', input_dataset=raw.header_info)
        with pytest.raises(ValueError, match='时间'):
            backend.export_artifact_segy(pid, 'L01', art.artifact_id, tmp_path / 'unknown.sgy')
    finally:
        backend.shutdown()


def test_segy_preserves_group_xy_without_projecting_it_onto_a_line(tmp_path):
    path = _external_profile(tmp_path / 'map.sgy', system=1, scalar=10)
    raw = bytearray(path.read_bytes())
    for i in range(3):
        struct.pack_into('>i', raw, 3600 + i * 246 + 84, 20 + i)
    path.write_bytes(raw)
    result = read_segy_fixed(path)
    assert result['header_info']['distance_axis_m'] is None
    assert result['header_info']['measurement_system'] == 1
    np.testing.assert_array_equal(result['trace_metadata']['segy_group_y_raw'], [20, 21, 22])
    np.testing.assert_array_equal(result['trace_metadata']['segy_coordinate_scalar'], [10, 10, 10])


def test_export_declares_trace_count_and_rejects_loss_of_a_complete_trace(tmp_path):
    from core.gpr_vendor_readers import GPRFormatReadError

    path = write_segy(tmp_path / 'truncated.sgy', np.ones((3, 2)), time_axis_ns=np.arange(3.))
    raw = path.read_bytes()
    assert struct.unpack_from('>I', raw, 3296)[0] == 0x01020304
    assert struct.unpack_from('>Q', raw, 3512)[0] == 2
    path.write_bytes(raw[:-252])
    with pytest.raises(GPRFormatReadError, match='道数'):
        read_segy_fixed(path)
