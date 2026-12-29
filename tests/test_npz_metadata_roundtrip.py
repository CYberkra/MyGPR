"""NPZ reopening and project import keep physical axes and their provenance."""
import json
import io
import zipfile
import numpy as np
import pytest

from core.gpr_data_model import (GPRDataSet, load_gpr_dataset,
                                 load_gpr_dataset_for_import, time_to_depth_axis)
from core.chunked_gpr_io import load_npz_for_import
from mygpr.interfaces.backend import MyGPRBackend


def _assert_dataset(dataset, original):
    assert dataset.dielectric_constant == original.dielectric_constant
    assert dataset.time_window_ns == original.time_window_ns
    for name in ('matrix', 'distance_axis_m', 'time_axis_ns', 'depth_axis_m'):
        np.testing.assert_array_equal(getattr(dataset, name), getattr(original, name))
    restored_metadata = dataset.metadata.get('metadata') or dataset.metadata
    for key, value in original.metadata.items():
        assert restored_metadata[key] == value


@pytest.mark.parametrize('endpoint', [False, True])
@pytest.mark.parametrize('offset', [0., 40.])
@pytest.mark.parametrize('samples', [1, 8])
def test_npz_roundtrip_keeps_sampling_metadata_through_project_reopen(
        tmp_path, endpoint, offset, samples):
    axis = offset + np.arange(samples, dtype=np.float32) * 2.
    metadata = dict(time_axis_endpoint=endpoint, time_cut_offset_ns=offset,
                    time_step_s=2e-9, distance_axis_status='known',
                    scientific_provenance={'calibration': 'original', 'accepted': True})
    original = GPRDataSet(
        'L01', np.arange(samples * 3, dtype=np.float32).reshape(samples, 3),
        np.array([0., 3., 6.], np.float32), axis, time_to_depth_axis(axis, 4.),
        time_window_ns=2. * (samples - int(endpoint)), dielectric_constant=4.,
        metadata=metadata)
    path = original.save_npz(tmp_path / 'source.npz')
    _assert_dataset(load_gpr_dataset(path), original)
    staged = load_gpr_dataset_for_import(path, line_id='L02', staging_dir=tmp_path / 'stage')
    try:
        _assert_dataset(staged, original)
    finally:
        staged.matrix._mmap.close()
    backend = MyGPRBackend.create_default(max_workers=1)
    project = backend.projects.create_project(tmp_path / 'project', name='NPZ round trip')
    try:
        backend.projects.import_line_source(project.project_id, 'L01', path)
        store = backend.projects._session(project.project_id)._store
        _assert_dataset(store.load_gpr_dataset('L01'), original)
        backend.projects.close_project(project.project_id)
        project = backend.projects.open_project(project.root_path)
        _assert_dataset(backend.projects._session(project.project_id)._store.load_gpr_dataset('L01'),
                        original)
    finally:
        backend.shutdown()


def test_npz_invalid_axis_closes_matrix_before_removing_staged_output(tmp_path):
    path = tmp_path / 'invalid-axis.npz'
    np.savez(path, matrix=np.ones((8, 3), np.float32),
             time_axis_ns=np.ones((2, 4), np.float32))
    output = tmp_path / 'matrix.npy'
    with pytest.raises(ValueError, match='NPZ axis is invalid'):
        load_npz_for_import(path, output)
    assert not output.exists()


def test_npz_object_metadata_does_not_require_pickle_or_leave_project_staging(tmp_path):
    path = tmp_path / 'object-metadata.npz'
    np.savez(path, matrix=np.ones((8, 3), np.float32),
             metadata=np.array({'unsupported': 'object metadata'}, dtype=object))
    backend = MyGPRBackend.create_default(max_workers=1)
    project = backend.projects.create_project(tmp_path / 'project', name='No pickle import')
    try:
        backend.projects.import_line_source(project.project_id, 'L01', path)
        np.testing.assert_array_equal(backend.projects.read_dataset(project.project_id, 'L01').data,
                                      np.ones((8, 3), np.float32))
        assert not list((tmp_path / 'project' / 'raw' / 'L01').glob('.import_staging_*'))
    finally:
        backend.shutdown()


@pytest.mark.parametrize('field', ['dielectric_constant', 'time_window_ns'])
def test_npz_invalid_numeric_header_releases_import_matrix(tmp_path, field):
    path = tmp_path / 'invalid-header.npz'
    np.savez(path, matrix=np.ones((8, 3), np.float32),
             metadata=np.array(json.dumps({field: 'invalid number'})))
    stage = tmp_path / 'stage'
    with pytest.raises(ValueError, match='invalid number'):
        load_gpr_dataset_for_import(path, line_id='L01', staging_dir=stage)
    assert not (stage / 'matrix.npy').exists()


@pytest.mark.parametrize('staged', [False, True])
def test_npz_oversized_metadata_is_rejected_before_member_allocation(tmp_path, monkeypatch, staged):
    from core import chunked_gpr_io

    monkeypatch.setattr(chunked_gpr_io, 'MAX_NPZ_METADATA_BYTES', 64, raising=False)
    path = tmp_path / 'large-metadata.npz'
    np.savez_compressed(path, matrix=np.ones((8, 3), np.float32), metadata=np.array('x' * 40000))
    with np.load(path, allow_pickle=False) as archive:
        archive_type = type(archive)
    original = archive_type.__getitem__

    def forbid_metadata_read(self, key):
        assert key != 'metadata', 'metadata member was allocated before its size check'
        return original(self, key)

    monkeypatch.setattr(archive_type, '__getitem__', forbid_metadata_read)
    with pytest.raises(ValueError, match='metadata.*too large'):
        if staged:
            load_gpr_dataset_for_import(path, line_id='L01', staging_dir=tmp_path / 'stage')
        else:
            load_gpr_dataset(path)
    assert not (tmp_path / 'stage' / 'matrix.npy').exists()


@pytest.mark.parametrize('staged', [False, True])
def test_npz_forged_metadata_header_cannot_request_an_unbounded_array(tmp_path, monkeypatch, staged):
    matrix = io.BytesIO()
    np.save(matrix, np.ones((8, 3), np.float32))
    metadata = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        metadata, dict(descr='<U3000000', fortran_order=False, shape=()))
    path = tmp_path / 'forged-metadata.npz'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('matrix.npy', matrix.getvalue())
        archive.writestr('metadata.npy', metadata.getvalue())
    with np.load(path, allow_pickle=False) as archive:
        archive_type = type(archive)
    original = archive_type.__getitem__

    def forbid_metadata_read(self, key):
        assert key != 'metadata', 'forged metadata header reached array allocation'
        return original(self, key)

    monkeypatch.setattr(archive_type, '__getitem__', forbid_metadata_read)
    with pytest.raises(ValueError, match='metadata.*too large'):
        if staged:
            load_gpr_dataset_for_import(path, line_id='L01', staging_dir=tmp_path / 'stage')
        else:
            load_gpr_dataset(path)
    assert not (tmp_path / 'stage' / 'matrix.npy').exists()


@pytest.mark.parametrize('metadata', [None, '{invalid'])
def test_legacy_npz_without_valid_metadata_keeps_default_header_and_saved_axes(tmp_path, metadata):
    path = tmp_path / 'legacy.npz'
    axes = dict(time_axis_ns=np.arange(8, dtype=np.float32) * 2.,
                distance_axis_m=np.array([0., 3., 6.], np.float32))
    contents = dict(matrix=np.ones((8, 3), np.float32), **axes)
    if metadata is not None:
        contents['metadata'] = np.array(metadata)
    np.savez(path, **contents)
    regular = load_gpr_dataset(path, dielectric_constant=5.)
    staged = load_gpr_dataset_for_import(path, line_id='legacy', staging_dir=tmp_path / 'stage',
                                        dielectric_constant=5.)
    try:
        for dataset in (regular, staged):
            assert dataset.dielectric_constant == 5.
            assert dataset.time_window_ns == 14.
            np.testing.assert_array_equal(dataset.time_axis_ns, axes['time_axis_ns'])
            np.testing.assert_array_equal(dataset.depth_axis_m,
                                          time_to_depth_axis(axes['time_axis_ns'], 5.))
    finally:
        staged.matrix._mmap.close()


def test_npz_auto_and_project_readers_agree_on_member_and_explicit_axes(tmp_path):
    from core.gpr_io import auto_load_data
    path = tmp_path / 'profile.npz'
    matrix = np.arange(24, dtype=np.float32).reshape(8, 3)
    time = np.arange(100, 180, 10, dtype=np.float32)
    distance = np.array([10., 10.25, 10.5], np.float32)
    # Metadata can precede data. No explicit endpoint or step in this old file.
    np.savez(path, metadata=np.array(json.dumps({'time_window_ns': 70.})),
             time_axis_ns=time, distance_axis_m=distance, data=matrix)
    result = auto_load_data(path)
    header = result['header_info']
    assert header['npz_key'] == 'data'
    assert header['total_time_ns'] == 70.
    assert header['trace_interval_m'] == .25
    np.testing.assert_array_equal(header['distance_axis_m'], distance)
    np.testing.assert_array_equal(header['time_axis_ns'], time)
    staged = load_gpr_dataset_for_import(path, line_id='L01', staging_dir=tmp_path / 'stage')
    try:
        for dataset in (load_gpr_dataset(path), staged):
            np.testing.assert_array_equal(dataset.matrix, matrix)
            np.testing.assert_array_equal(dataset.time_axis_ns, time)
            assert dataset.metadata['time_axis_endpoint'] is True
            assert dataset.metadata['time_step_s'] == pytest.approx(1e-8)
    finally:
        staged.matrix._mmap.close()


@pytest.mark.parametrize('axis,bad', [('distance_axis_m', [0., 1.]), ('time_axis_ns', [1., 2.]),
                                      ('depth_axis_m', [0., 1., 2., np.nan])])
def test_npz_rejects_invalid_saved_axes_in_both_paths(tmp_path, axis, bad):
    path = tmp_path / 'broken.npz'
    np.savez(path, matrix=np.ones((4, 3), np.float32), **{axis: bad})
    with pytest.raises(ValueError, match=axis):
        load_gpr_dataset(path)
    with pytest.raises(ValueError, match=axis):
        load_gpr_dataset_for_import(path, line_id='L01', staging_dir=tmp_path / 'stage')
    assert not (tmp_path / 'stage' / 'matrix.npy').exists()


def test_npz_uncalibrated_replacement_cannot_export_old_distance_or_default_time(tmp_path):
    from mygpr.domain.processing.models import PipelineDefinition, PipelineStep
    backend = MyGPRBackend.create_default(max_workers=1)
    try:
        project = backend.projects.create_project(tmp_path / 'project', name='NPZ unknown')
        pid = project.project_id
        matrix = np.arange(32, dtype=np.float32).reshape(8, 4)
        backend.projects.save_line_dataset(pid, 'L01', matrix, length_m=12., time_window_ns=80.)
        backend.projects.update_line_properties(pid, 'L01', 9., False, 42.)
        path = tmp_path / 'unknown.npz'
        np.savez(path, matrix=matrix)
        backend.acquisition.import_line(pid, path, line_id='L01')
        art = backend.project_processing.execute_pipeline(pid, 'L01', PipelineDefinition(
            steps=(PipelineStep('dewow', {'window': 3}),)))
        backend.projects.close_project(pid)
        pid = backend.projects.open_project(project.root_path).project_id
        for saved in (backend.projects.read_dataset(pid, 'L01'),
                      backend.projects.read_artifact_dataset(pid, 'L01', art.artifact_id)):
            assert saved.header_info['distance_axis_status'] == 'unknown'
            assert saved.header_info['time_axis_status'] == 'unknown'
            assert saved.header_info['length_m'] == saved.header_info['time_window_ns'] == 0.
        out = tmp_path / 'preserve.sgy'
        out.write_bytes(b'original')
        with pytest.raises(ValueError, match='时间'):
            backend.export_artifact_segy(pid, 'L01', art.artifact_id, out)
        assert out.read_bytes() == b'original'
    finally:
        backend.shutdown()


def test_npz_scalar_calibration_restores_half_open_window_offset_and_spacing(tmp_path):
    header = {'time_axis_endpoint': False, 'time_step_s': 2e-9, 'time_cut_offset_ns': 40.,
              'trace_interval_m': .125}
    path = tmp_path / 'calibrated.npz'
    np.savez(path, matrix=np.ones((4, 3)), metadata=np.array(json.dumps(header)))
    data = load_gpr_dataset(path)
    assert data.time_window_ns == pytest.approx(8.)
    np.testing.assert_array_equal(data.time_axis_ns, [40., 42., 44., 46.])
    np.testing.assert_array_equal(data.distance_axis_m, [0., .125, .25])
    assert data.metadata['time_axis_status'] == 'known'
    assert data.metadata['distance_axis_status'] == 'provided_length'


def test_legacy_saved_zero_window_stays_unknown(tmp_path):
    from core.project_storage_backend import LegacyProjectStorageBackend

    directory = tmp_path / 'processed' / 'L01'
    directory.mkdir(parents=True)
    np.save(directory / 'L01_processed_1.npy', np.ones((4, 3), np.float32))
    header = {'time_axis_status': 'unknown', 'time_window_ns': 0., 'distance_axis_status': 'unknown'}
    (directory / 'L01_processing_manifest_1.json').write_text(
        json.dumps({'input_dataset': header}), encoding='utf-8')
    saved = LegacyProjectStorageBackend(tmp_path, None).load_processing_artifact('L01', 'L01_processed_1')
    assert saved.time_window_ns == 0.
    np.testing.assert_array_equal(saved.time_axis_ns, np.zeros(4))
    assert saved.metadata['time_axis_status'] == saved.metadata['distance_axis_status'] == 'unknown'
