"""Real controller signal paths retain preview and submitted-job identity."""
from types import SimpleNamespace

import pytest

pytest.importorskip('PyQt6')
from PyQt6.QtCore import QObject, pyqtSignal

from ui.controllers.processing_controller import ProcessingController
from ui.controllers.project_controller import ProjectController, _PreviewArtifactCommand, _PreviewLineCommand


class Bridge(QObject):
    job_completed = pyqtSignal(str, bool, str, object)

    def __init__(self):
        super().__init__()
        self.watched = []

    def watch(self, job_id, *, title):
        self.watched.append(job_id)


@pytest.mark.parametrize('result', [{'artifact_id': 'actual'}, SimpleNamespace(artifact_id='actual')])
def test_pipeline_watcher_reports_only_its_exact_final_artifact(qapp, result):
    bridge = Bridge()
    submissions = []
    backend = SimpleNamespace(submit_project_pipeline=lambda *args, **kwargs:
                              submissions.append((args, kwargs)) or 'mine')
    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=backend, job_bridge=bridge))
    ready, finished = [], []
    controller.run_result_ready.connect(lambda job_id, aid: ready.append((job_id, aid)))
    controller.run_finished.connect(lambda success, message: finished.append((success, message)))
    assert controller.run_pipeline('P', 'L01', {'steps': [{'method_id': 'dewow', 'params': {'window': 23}}]},
                                   'result', input_artifact_id='input-A') == 'mine'
    assert submissions[0][1]['input_artifact_id'] == 'input-A'
    assert bridge.watched == ['mine']
    bridge.job_completed.emit('other', True, 'other complete', {'artifact_id': 'unrelated'})
    assert ready == finished == []
    bridge.job_completed.emit('mine', True, 'saved', result)
    assert ready == [('mine', 'actual')]
    assert finished == [(True, 'saved')]
    bridge.job_completed.emit('mine', True, 'duplicate', {'artifact_id': 'duplicate'})
    assert ready == [('mine', 'actual')]


def failing_controller():
    def fail(*args, **kwargs):
        raise OSError('cannot read saved data')
    controller = ProjectController()
    controller._current = SimpleNamespace(project_id='P')
    controller.set_backend(SimpleNamespace(backend=SimpleNamespace(projects=SimpleNamespace(
        get_artifact_dataset_info=fail, get_dataset_info=fail))))
    return controller


def test_preview_failure_signal_contains_captured_context(qapp):
    controller = failing_controller()
    scoped, legacy = [], []
    controller.preview_context_failed.connect(lambda *args: scoped.append(args))
    controller.preview_failed.connect(legacy.append)
    _PreviewArtifactCommand(controller, 'P', 'L01', 'A', 0, False).execute()
    assert scoped == [('P', 'L01', 'A', 'cannot read saved data')]
    assert len(legacy) == 1
    _PreviewLineCommand(controller, 'P', 'L01', 0).execute()
    assert scoped[-1] == ('P', 'L01', '', 'cannot read saved data')


def test_comparison_artifact_preview_uses_reference_channel(qapp):
    controller = failing_controller()
    comparison, regular = [], []
    controller.comparison_artifact_preview_ready.connect(lambda *args: comparison.append(args))
    controller.artifact_preview_ready.connect(lambda *args: regular.append(args))
    _PreviewArtifactCommand(controller, 'P', 'L02', 'A2', 0, False, reference_request='token2').execute()
    assert comparison == [('P', 'L02', 'A2', 'token2', None, 'cannot read saved data')]
    assert regular == []


def test_preview_failure_from_old_context_is_discarded_even_without_strict_generation(qapp):
    controller = failing_controller()
    scoped, legacy = [], []
    controller.preview_context_failed.connect(lambda *args: scoped.append(args))
    controller.preview_failed.connect(legacy.append)
    command = _PreviewArtifactCommand(controller, 'P', 'L01', 'A', 0, False)
    controller.invalidate_artifact_previews()
    command.execute()
    assert scoped == legacy == []


def test_preview_failure_from_previous_project_is_discarded(qapp):
    controller = failing_controller()
    scoped = []
    controller.preview_context_failed.connect(lambda *args: scoped.append(args))
    command = _PreviewArtifactCommand(controller, 'P', 'L01', 'A', 0, False)
    controller._current = SimpleNamespace(project_id='replacement-project')
    command.execute()
    assert scoped == []


@pytest.mark.parametrize('reference_first', [True, False])
@pytest.mark.parametrize('reference_finishes_first', [True, False])
def test_regular_and_comparison_artifact_requests_do_not_cancel_each_other(
        qapp, monkeypatch, reference_first, reference_finishes_first):
    from ui.controllers import project_controller as module

    controller = failing_controller()
    commands = []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    regular, comparison = [], []
    controller.preview_context_failed.connect(lambda *args: regular.append(args))
    controller.comparison_artifact_preview_ready.connect(lambda *args: comparison.append(args))
    requests = [lambda: controller.preview_artifact('L01', 'A', strict_generation=False),
                lambda: controller.preview_comparison_artifact('P', 'L01', 'A', 'ref')]
    if reference_first:
        requests.reverse()
    for request in requests:
        request()
    commands.sort(key=lambda command: bool(command._reference_request) != reference_finishes_first)
    for command in commands:
        command.execute()
    assert regular == [('P', 'L01', 'A', 'cannot read saved data')]
    assert comparison == [('P', 'L01', 'A', 'ref', None, 'cannot read saved data')]


def test_visible_artifact_request_survives_superseded_strict_focus(qapp, monkeypatch):
    from ui.controllers import project_controller as module
    from ui.pages.processing_page import ProcessingPage
    from tests.test_processing_workspace_flow import artifact, bundle

    controller = failing_controller()
    commands, failures = [], []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    page = ProcessingPage()
    page.set_project_context('P')
    page.set_line_label('L01')
    page.set_original_bundle(bundle())
    page.set_artifacts([artifact('A'), artifact('B')])
    page.artifact_preview_requested.connect(
        lambda aid: controller.preview_artifact('L01', aid, strict_generation=False))
    controller.preview_context_failed.connect(page.set_preview_failure)
    controller.preview_context_failed.connect(lambda *args: failures.append(args))

    assert page.select_artifact('A')
    controller.preview_artifact('L01', 'A', strict_generation=True)
    assert page.select_artifact('B')
    controller.preview_artifact('L01', 'B', strict_generation=True)
    visible_a = next(command for command in commands if command._artifact_id == 'A' and not command._check_generation)
    focus_a = next(command for command in commands if command._artifact_id == 'A' and command._check_generation)
    focus_b = next(command for command in commands if command._artifact_id == 'B' and command._check_generation)
    focus_a.execute()
    focus_b.execute()
    visible_a.execute()

    assert [item[2] for item in failures] == ['B', 'A']
    assert page._sources['artifact:A']['error'] == 'cannot read saved data'
    assert 'A' not in page._preview_requested
    assert page._workspace.active_key() == 'artifact:B'
    assert page.select_artifact('A')
    assert page.retry_preview('artifact:A')
    assert commands[-1] is not visible_a and commands[-1]._artifact_id == 'A'
    page.close()
    page.deleteLater()


def test_older_visible_completion_cannot_overwrite_newer_strict_completion(qapp, monkeypatch):
    from ui.controllers import project_controller as module

    controller = failing_controller()
    commands, failures = [], []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    controller.preview_context_failed.connect(lambda *args: failures.append(args))
    controller.preview_artifact('L01', 'A', strict_generation=False)
    controller.preview_artifact('L01', 'A', strict_generation=True)
    commands[1].execute()
    commands[0].execute()
    assert failures == [('P', 'L01', 'A', 'cannot read saved data')]


def test_unknown_digest_inflight_revalidation_ignores_focus_and_old_token(qapp, monkeypatch):
    from ui.controllers import project_controller as module
    from ui.pages.processing_page import ProcessingPage
    from tests.test_processing_workspace_flow import artifact, bundle

    controller = failing_controller()
    commands = []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    page = ProcessingPage()
    page.set_project_context('P')
    page.set_line_label('L01')
    page.set_original_bundle(bundle())
    unknown = artifact('A')
    unknown.sha256 = ''
    page.set_artifacts([unknown])
    page.artifact_scoped_preview_requested.connect(
        lambda aid, token: controller.preview_artifact('L01', aid, strict_generation=False, request_token=token))
    controller.artifact_scoped_preview_ready.connect(page.set_scoped_artifact_preview)
    controller.preview_context_failed.connect(page.set_focus_preview_failure)
    page.select_artifact('A')
    first = commands[-1]
    controller.preview_artifact('L01', 'A', strict_generation=True)
    focus = commands[-1]
    page.set_artifacts([unknown])
    page.set_artifacts([unknown])
    assert len(commands) == 2
    focus.execute()
    assert not page._sources['artifact:A'].get('error')
    first.execute()
    assert len(commands) == 3 and commands[-1]._request_token != first._request_token
    assert not page._sources['artifact:A'].get('error')
    commands[-1].execute()
    assert page._sources['artifact:A']['error'] == 'cannot read saved data'
    assert 'A' not in page._preview_requested
    page.close()
    page.deleteLater()


@pytest.mark.parametrize('outcome', ['success', 'failure'])
def test_queued_older_focus_cannot_overwrite_newer_scoped_result(qapp, monkeypatch, outcome):
    from threading import Thread
    from ui.controllers import project_controller as module
    from ui.pages.processing_page import ProcessingPage
    from tests.test_processing_workspace_flow import artifact, bundle

    controller = failing_controller()
    commands = []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    page = ProcessingPage()
    page.set_project_context('P')
    page.set_line_label('L01')
    page.set_original_bundle(bundle())
    page.set_artifacts([artifact('A')])
    page.artifact_scoped_preview_requested.connect(
        lambda aid, token: controller.preview_artifact('L01', aid, strict_generation=False, request_token=token))
    controller.artifact_scoped_preview_ready.connect(page.set_scoped_artifact_preview)
    controller.artifact_preview_ready.connect(page.set_focus_artifact_bundle)
    controller.preview_context_failed.connect(page.set_focus_preview_failure)
    controller.preview_artifact('L01', 'A', strict_generation=True)
    focus = commands[-1]
    page.select_artifact('A')
    scoped = commands[-1]
    stale = bundle()
    args = ('artifact_preview_ready', 'A', stale) if outcome == 'success' else (
        'preview_context_failed', 'P', 'L01', 'A', 'stale failure')
    worker = Thread(target=lambda: focus._publish(*args))
    worker.start()
    worker.join()
    fresh = bundle()
    scoped._publish('artifact_scoped_preview_ready', 'P', 'L01', 'A', scoped._request_token, fresh, '')
    qapp.processEvents()
    assert page._sources['artifact:A']['bundle'] is fresh
    assert not page._sources['artifact:A'].get('error')
    page.close()
    page.deleteLater()


def test_closing_and_reopening_artifact_rejects_queued_old_focus(qapp, monkeypatch):
    from threading import Thread
    from ui.controllers import project_controller as module
    from ui.pages.processing_page import ProcessingPage
    from tests.test_processing_workspace_flow import artifact, bundle

    controller = failing_controller()
    commands = []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    page = ProcessingPage()
    page.set_project_context('P')
    page.set_line_label('L01')
    page.set_original_bundle(bundle())
    page.set_artifacts([artifact('A')])
    page.artifact_scoped_preview_requested.connect(
        lambda aid, token: controller.preview_artifact('L01', aid, strict_generation=False, request_token=token))
    page.artifact_focus_invalidated.connect(controller.invalidate_artifact_focus)
    controller.artifact_scoped_preview_ready.connect(page.set_scoped_artifact_preview)
    controller.artifact_preview_ready.connect(page.set_focus_artifact_bundle)
    controller.preview_artifact('L01', 'A', strict_generation=True)
    focus = commands[-1]
    page.select_artifact('A')
    worker = Thread(target=lambda: focus._publish('artifact_preview_ready', 'A', bundle()))
    worker.start()
    worker.join()
    page._workspace.close_source('artifact:A')
    page.select_artifact('A')
    qapp.processEvents()
    assert page._sources['artifact:A']['bundle'] is None
    fresh = bundle()
    current = commands[-1]
    current._publish('artifact_scoped_preview_ready', 'P', 'L01', 'A', current._request_token, fresh, '')
    assert page._sources['artifact:A']['bundle'] is fresh
    page.close()
    page.deleteLater()


def test_comparison_artifact_survives_line_switch_and_other_artifact_deletion(qapp, monkeypatch):
    from ui.controllers import project_controller as module

    controller = failing_controller()
    commands, received = [], []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    controller.comparison_artifact_preview_ready.connect(lambda *args: received.append(args))
    controller.preview_comparison_artifact('P', 'L02', 'A', 'ref')
    controller.invalidate_artifact_previews()
    controller.invalidate_comparison_artifact_previews(
        SimpleNamespace(kind='artifacts', project_id='P', line_id='L02', targets=('B',)))
    commands[0].execute()
    assert received == [('P', 'L02', 'A', 'ref', None, 'cannot read saved data')]


@pytest.mark.parametrize('kind,targets', [('project', ()), ('lines', ('L02',)), ('artifacts', ('A',))])
def test_deleted_comparison_target_invalidates_old_request_but_allows_new_one(
        qapp, monkeypatch, kind, targets):
    from ui.controllers import project_controller as module

    controller = failing_controller()
    commands, received = [], []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    controller.comparison_artifact_preview_ready.connect(lambda *args: received.append(args))
    controller.preview_comparison_artifact('P', 'L02', 'A', 'old')
    controller.invalidate_comparison_artifact_previews(
        SimpleNamespace(kind=kind, project_id='P', line_id='L02', targets=targets))
    controller.preview_comparison_artifact('P', 'L02', 'A', 'new')
    commands[0].execute()
    commands[1].execute()
    assert received == [('P', 'L02', 'A', 'new', None, 'cannot read saved data')]


@pytest.mark.parametrize('change', ['delete', 'project'])
def test_queued_comparison_artifact_result_is_checked_again_on_gui_thread(qapp, change):
    from threading import Thread

    controller = failing_controller()
    received = []
    controller.comparison_artifact_preview_ready.connect(lambda *args: received.append(args))
    command = _PreviewArtifactCommand(controller, 'P', 'L02', 'A', 0, False, reference_request='ref')
    worker = Thread(target=command.execute)
    worker.start()
    worker.join()
    assert received == []  # worker's signal is still queued to the GUI thread
    if change == 'delete':
        controller.invalidate_comparison_artifact_previews(
            SimpleNamespace(kind='artifacts', project_id='P', line_id='L02', targets=('A',)))
    else:
        controller._project_context_generation += 1
    qapp.processEvents()
    assert received == []


def test_comparison_artifact_without_backend_reports_failure(qapp):
    controller = ProjectController()
    controller._current = SimpleNamespace(project_id='P')
    received = []
    controller.comparison_artifact_preview_ready.connect(lambda *args: received.append(args))
    controller.preview_comparison_artifact('P', 'L02', 'A', 'ref')
    assert received and received[0][:4] == ('P', 'L02', 'A', 'ref')
    assert received[0][4] is None and received[0][5]


@pytest.mark.parametrize('artifact_id', ['', 'A'])
def test_visible_preview_without_backend_leaves_retryable_error(qapp, artifact_id):
    from ui.pages.processing_page import ProcessingPage
    from tests.test_processing_workspace_flow import artifact

    controller = ProjectController()
    controller._current = SimpleNamespace(project_id='P')
    page = ProcessingPage()
    page.set_project_context('P')
    page.set_line_label('L01')
    page.original_preview_requested.connect(lambda: controller.preview_line('L01'))
    page.artifact_preview_requested.connect(
        lambda aid: controller.preview_artifact('L01', aid, strict_generation=False))
    controller.preview_context_failed.connect(page.set_preview_failure)
    if artifact_id:
        page.set_artifacts([artifact('A')])
        assert page.select_artifact('A')
        key = 'artifact:A'
    else:
        assert page.select_original()
        key = 'original'
    assert page._sources[key]['error'] == '后端尚未就绪'
    assert (artifact_id or 'original') not in page._preview_requested
    assert key not in page._workspace._pending
    assert not page._workspace.group_widget().status.retry.isHidden()
    page.close()
    page.deleteLater()


@pytest.mark.parametrize('kind,project_id,line_id,targets', [
    ('spatial', 'P', '', ('spatial-1',)),
    ('lines', 'P', '', ('L02',)),
    ('artifacts', 'P', 'L01', ('B',)),
    ('project', 'other', '', ('other',)),
])
def test_deleting_unrelated_resources_does_not_strand_bscan_requests(
        qapp, monkeypatch, kind, project_id, line_id, targets):
    from ui.controllers import permanent_delete_controller as delete_module
    from ui.controllers import project_controller as project_module

    controller = failing_controller()
    controller._backend().maintenance = SimpleNamespace(deletion=object())
    previews, deletions, failures = [], [], []
    monkeypatch.setattr(project_module, 'run_command', lambda command, **_kwargs: previews.append(command))
    monkeypatch.setattr(delete_module, 'run_command', lambda command, **_kwargs: deletions.append(command))
    monkeypatch.setattr(controller, 'refresh_lines', lambda: None)
    monkeypatch.setattr(controller, 'refresh_artifacts', lambda _line: None)
    monkeypatch.setattr(controller, 'refresh_all_artifacts', lambda: None)
    controller.preview_context_failed.connect(lambda *args: failures.append(args))
    plan = SimpleNamespace(kind=kind, project_id=project_id, line_id=line_id, targets=targets)
    request = {'generation': controller._project_context_generation, 'plan': plan, 'stage': 'preview'}
    controller.deletion.pending = request

    controller.preview_line('L01')
    controller.preview_artifact('L01', 'A', strict_generation=False)
    controller.deletion.confirm(plan, True)
    assert len(deletions) == 1
    for command in previews:
        command.execute()
    assert {(item[1], item[2]) for item in failures} == {('L01', ''), ('L01', 'A')}

    previews.clear()
    controller.preview_line('L01')
    controller.preview_artifact('L01', 'A', strict_generation=False)
    controller.deletion._deliver((request, 'execute', None, '', False))
    for command in previews:
        command.execute()
    assert len(failures) == 4


@pytest.mark.parametrize('kind,targets', [('lines', ('L01',)), ('project', ('P',))])
def test_deleting_line_or_project_fences_queued_raw_and_artifact_previews(
        qapp, monkeypatch, kind, targets):
    from threading import Thread
    from ui.controllers import project_controller as module

    controller = failing_controller()
    commands, failures = [], []
    monkeypatch.setattr(module, 'run_command', lambda command, **_kwargs: commands.append(command))
    controller.preview_context_failed.connect(lambda *args: failures.append(args))
    controller.preview_line('L01')
    controller.preview_artifact('L01', 'A', strict_generation=False)
    for command in commands:
        worker = Thread(target=command.execute)
        worker.start()
        worker.join()
    assert failures == []
    controller.invalidate_deleted_previews(
        SimpleNamespace(kind=kind, project_id='P', line_id='', targets=targets))
    qapp.processEvents()
    assert failures == []


def test_deleting_artifact_does_not_drop_same_id_on_other_lines(qapp):
    import numpy as np
    from core.gui_rendering import PreviewBundle
    from ui.coordinator_project import ProjectChain
    from ui.pages.processing_page import ProcessingPage

    page = ProcessingPage()
    page.set_project_context('P')
    page.set_lines([SimpleNamespace(line_id=line, name=line) for line in ('L01', 'L02', 'L03')])
    page.set_line_label('L01')
    bundle = PreviewBundle(np.zeros((4, 4)), -1, 1, 4, 4)
    page.set_original_bundle(bundle)
    page._sources['artifact:A'] = dict(key='artifact:A', artifact_id='A', revision='1', bundle=bundle)
    comparisons = page._comparison.sources
    keys = {line: f'compare:{page._comparison.epoch}:{line}:artifact:A' for line in ('L02', 'L03')}
    for line, key in keys.items():
        comparisons[key] = dict(key=key, line_id=line, artifact_id='A', bundle=bundle, comparison=True)
    page._sync_sources()
    chain = ProjectChain(SimpleNamespace(current_project_id=lambda: 'P', page=lambda _name: page))
    chain.on_preview_context_invalidated('other', 'L02', 'A')
    assert keys['L02'] in comparisons
    chain.on_preview_context_invalidated('P', 'L02', 'A')
    assert page._sources['artifact:A']['bundle'] is bundle
    assert keys['L02'] not in comparisons
    assert comparisons[keys['L03']]['bundle'] is bundle
    page.release_deleted_previews(SimpleNamespace(kind='artifacts', project_id='P',
                                                   line_id='L02', targets=('A',)))
    assert page._sources['artifact:A']['bundle'] is bundle
    assert keys['L02'] not in comparisons
    assert comparisons[keys['L03']]['bundle'] is bundle
    page._preview_requested.add('A')
    chain.on_preview_context_invalidated('P', 'L01', 'A')
    assert 'artifact:A' not in page._sources
    assert 'artifact:A' not in page._workspace._sources
    assert 'A' not in page._preview_requested
    assert comparisons[keys['L03']]['bundle'] is bundle
    page.close()
    page.deleteLater()
    qapp.processEvents()


def test_pipeline_completion_contains_job_identity_for_coordinator(qapp):
    from ui.coordinator_processing import ProcessingChain
    bridge = Bridge()
    job_ids = iter(['mine', 'other'])
    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=SimpleNamespace(
        submit_project_pipeline=lambda *args, **kwargs: next(job_ids)), job_bridge=bridge))
    chain = ProcessingChain(SimpleNamespace())
    chain.processing_job_id = 'mine'
    completed = []
    chain.on_run_finished = lambda success, message: completed.append((success, message))
    controller.run_context_finished.connect(chain.on_run_context_finished)
    definition = {'steps': [{'method_id': 'dewow', 'params': {}}]}
    controller.run_pipeline('P', 'L01', definition, 'mine')
    controller.run_pipeline('P', 'L02', definition, 'other')
    bridge.job_completed.emit('other', True, 'other saved', {'artifact_id': 'other-output'})
    assert completed == []
    bridge.job_completed.emit('mine', True, 'mine saved', {'artifact_id': 'mine-output'})
    assert completed == [(True, 'mine saved')]


def test_pipeline_watcher_observes_completion_raised_during_watch(qapp):
    class ImmediateBridge(Bridge):
        def watch(self, job_id, *, title):
            super().watch(job_id, title=title)
            self.job_completed.emit(job_id, True, 'already complete', {'artifact_id': 'actual'})
    bridge = ImmediateBridge()
    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=SimpleNamespace(
        submit_project_pipeline=lambda *args, **kwargs: 'mine'), job_bridge=bridge))
    ready = []
    controller.run_result_ready.connect(lambda job_id, aid: ready.append((job_id, aid)))
    controller.run_pipeline('P', 'L01', {'steps': [{'method_id': 'dewow', 'params': {}}]}, 'mine')
    assert ready == [('mine', 'actual')]


def test_coordinator_freezes_submission_before_immediate_watcher_completion(qapp):
    from ui.coordinator_processing import ProcessingChain
    from ui.pages.processing_page import ProcessingPage
    from tests.test_processing_workspace_flow import artifact, bundle
    class ImmediateBridge(Bridge):
        def watch(self, job_id, *, title):
            self.job_completed.emit(job_id, True, 'saved', {'artifact_id': 'actual'})
    page = ProcessingPage()
    page.set_line_label('L01')
    page.set_original_bundle(bundle())
    page._pipeline_list.add_step('dewow', 'Dewow', {})
    bridge = ImmediateBridge()
    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=SimpleNamespace(
        submit_project_pipeline=lambda *args, **kwargs: 'mine'), job_bridge=bridge))
    coordinator = SimpleNamespace(processing_controller=controller,
        project_controller=SimpleNamespace(refresh_lines=lambda: None,
            refresh_artifacts=lambda line_id: page.set_artifacts([artifact('actual')])),
        require_line=lambda: 'L01', current_project_id=lambda: '', page=lambda key: page,
        infobar=lambda *args: None, file_tree=lambda: None,
        project=SimpleNamespace(current_line_id='L01'))
    chain = ProcessingChain(coordinator)
    controller.run_submitted.connect(chain.on_run_submitted)
    controller.run_result_ready.connect(page.set_run_result)
    controller.run_context_finished.connect(chain.on_run_context_finished)
    chain.on_run_requested(page.current_pipeline())
    assert not page._running
    assert not chain.processing_job_id
    assert page.current_pipeline()['input_artifact_id'] == 'actual'
    page.close()
    page.deleteLater()


@pytest.mark.parametrize('artifact_id', ['', 'saved-input'])
def test_autotune_submission_preserves_source_header_and_trace_metadata(qapp, artifact_id):
    import numpy as np
    from ui.controllers.processing_controller import _AutotuneSubmitCommand

    bridge = Bridge()
    dataset = SimpleNamespace(data=np.zeros((32, 8), dtype=np.float32),
        header_info={'total_time_ns': 512., 'data_context': 'gprmax_impulse'},
        trace_metadata={'trace_axis_m': np.arange(8, dtype=np.float64)})
    reads, submissions = [], []

    def read(*args):
        reads.append(args)
        return dataset

    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=SimpleNamespace(
        projects=SimpleNamespace(read_dataset=read, read_artifact_dataset=read),
        submit_autotune=lambda *args, **kwargs: submissions.append(kwargs) or 'tune'), job_bridge=bridge))
    _AutotuneSubmitCommand(controller, 'P', 'L01', 'dewow', {'window': 9}, artifact_id).execute()
    assert reads == [('P', 'L01', artifact_id) if artifact_id else ('P', 'L01')]
    assert submissions[0]['header_info'] == dataset.header_info
    assert np.array_equal(submissions[0]['trace_metadata']['trace_axis_m'], dataset.trace_metadata['trace_axis_m'])


def test_pipeline_defaults_to_final_only_block_friendly_execution(qapp):
    bridge = Bridge()
    submissions = []
    backend = SimpleNamespace(submit_project_pipeline=lambda *args, **kwargs:
                              submissions.append(kwargs) or 'job')
    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=backend, job_bridge=bridge))
    controller.run_pipeline('P', 'L01', {'steps': [{'method_id': 'dewow', 'params': {}}]}, 'result')
    assert submissions[0]['save_intermediates'] is False


def test_batch_uses_per_line_inputs_and_never_shares_artifact_ids(qapp):
    bridge = Bridge()
    submissions = []
    job_ids = iter(['J1', 'J2'])
    backend = SimpleNamespace(submit_project_pipeline=lambda *args, **kwargs:
                              submissions.append((args, kwargs)) or next(job_ids))
    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=backend, job_bridge=bridge))
    jobs = controller.run_pipeline_batch(
        'P', ['L01', 'L02'], {'steps': [{'method_id': 'dewow', 'params': {}}]}, 'batch',
        input_artifact_ids={'L01': 'A1', 'L02': 'A2'}, save_intermediates=True)
    assert jobs == ['J1', 'J2']
    assert [call[1]['input_artifact_id'] for call in submissions] == ['A1', 'A2']
    assert all(call[1]['save_intermediates'] is True for call in submissions)


def test_project_batch_import_propagates_dielectric_to_backend(qapp):
    from ui.coordinator_project import ProjectChain
    bridge = Bridge()
    calls = []
    controller = ProjectController()
    controller._current = SimpleNamespace(project_id='P')
    controller.set_backend(SimpleNamespace(backend=SimpleNamespace(
        submit_batch_line_import=lambda *args, **kwargs: calls.append((args, kwargs)) or 'J1'), job_bridge=bridge))
    coordinator = SimpleNamespace(project_controller=controller, require_project=lambda: True,
        jobs=SimpleNamespace(import_job_ids=set(), import_forms={}), infobar=lambda *args: None,
        page=lambda name: SimpleNamespace(file_edit=SimpleNamespace(text=lambda: 'L01.npy; L02.npy')))
    ProjectChain(coordinator).on_import_requested({'sources': ['L01.npy', 'L02.npy'], 'dielectric': 16})
    assert calls == [(('P', ['L01.npy', 'L02.npy']), {'dielectric_constant': 16.0})]
    assert coordinator.jobs.import_job_ids == {'J1'}
    assert coordinator.jobs.import_forms == {'J1': 'L01.npy; L02.npy'}


def test_batch_partial_submission_does_not_report_full_success(qapp):
    from ui.coordinator_processing import ProcessingChain
    notices = []
    controller = SimpleNamespace(run_pipeline_batch=lambda *args, **kwargs: ['J1'])
    coordinator = SimpleNamespace(processing_controller=controller, project_controller=None,
        jobs=SimpleNamespace(register_batch=lambda *_: None),
        current_project_id=lambda: 'P', infobar=lambda *args: notices.append(args),
        project=SimpleNamespace(current_line_id='L01'))
    chain = ProcessingChain(coordinator)
    chain.on_batch_run_requested({'line_ids': ['L01', 'L02'], 'steps': [{'method_id': 'dewow'}]})
    chain.on_run_context_finished('J1', True, '')
    assert notices[-1][0] == 'warning'
    assert '1' in notices[-1][2]


def test_batch_submission_failure_is_not_treated_as_single_run_completion(qapp):
    from ui.coordinator_processing import ProcessingChain
    bridge = Bridge()
    def submit(project_id, line_id, *args, **kwargs):
        if line_id == 'L02':
            raise OSError('submission failed')
        return 'J1'
    controller = ProcessingController()
    controller.set_backend(SimpleNamespace(backend=SimpleNamespace(submit_project_pipeline=submit), job_bridge=bridge))
    notices = []
    coordinator = SimpleNamespace(processing_controller=controller, project_controller=None,
        jobs=SimpleNamespace(register_batch=lambda *_: None),
        current_project_id=lambda: 'P', infobar=lambda *args: notices.append(args),
        project=SimpleNamespace(current_line_id='L01'))
    chain = ProcessingChain(coordinator)
    single_completions = []
    chain.on_run_finished = lambda *args: single_completions.append(args)
    controller.run_context_finished.connect(chain.on_run_context_finished)
    chain.on_batch_run_requested({'line_ids': ['L01', 'L02'], 'steps': [{'method_id': 'dewow', 'params': {'window': 5}}]})
    bridge.job_completed.emit('J1', True, 'complete', {})
    assert not single_completions
    assert notices[-1][0] == 'warning'
    assert '1' in notices[-1][2]


def test_batch_immediate_completion_is_not_lost(qapp):
    from ui.coordinator_processing import ProcessingChain
    notices = []
    coordinator = SimpleNamespace(processing_controller=None, project_controller=None,
        jobs=SimpleNamespace(register_batch=lambda *_: None),
        current_project_id=lambda: 'P', infobar=lambda *args: notices.append(args),
        project=SimpleNamespace(current_line_id='L01'))
    chain = ProcessingChain(coordinator)
    def submit(*args, **kwargs):
        chain.on_run_context_finished('J1', True, '')
        return ['J1']
    coordinator.processing_controller = SimpleNamespace(run_pipeline_batch=submit)
    chain.on_batch_run_requested({'line_ids': ['L01'], 'steps': [{'method_id': 'dewow'}]})
    assert not chain.batch_job_ids
    assert notices[-1][0] == 'success'
