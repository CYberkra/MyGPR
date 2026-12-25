#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for Windows read-only/locked file deletion and unavailable project cleanup."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core import permanent_delete
from mygpr.application.project.deletion import PermanentDeletionService, _STALE_RECENT_FINGERPRINT


def test_remove_owned_path_clears_readonly_file_and_directory(tmp_path: Path):
    target_dir = tmp_path / "raw" / "L05"
    target_dir.mkdir(parents=True)
    h5_file = target_dir / "lineData_streaming.h5"
    h5_file.write_bytes(b"fake-hdf5")
    os.chmod(h5_file, stat.S_IREAD)

    permanent_delete.remove_owned_path(tmp_path / "raw", protected=set())
    assert not (tmp_path / "raw").exists()


def test_remove_owned_path_retries_transient_permission_error(tmp_path: Path):
    target = tmp_path / "locked.h5"
    target.write_bytes(b"data")

    real_unlink = Path.unlink
    attempts = {"count": 0}

    def flaky_unlink(self, *args, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            exc = PermissionError(13, "Access is denied", str(self))
            exc.winerror = 32  # simulate a Windows sharing violation on either CI platform
            raise exc
        return real_unlink(self, *args, **kwargs)

    with patch.object(Path, "unlink", flaky_unlink):
        permanent_delete.remove_owned_path(target, protected=set())

    assert attempts["count"] == 2
    assert not target.exists()


def test_deletion_service_allows_cleaning_unavailable_project_without_manifest(tmp_path: Path):
    missing_dir = tmp_path / "broken_star_project"
    missing_dir.mkdir()
    stray_file = missing_dir / "user_notes.txt"
    stray_file.write_text("keep me", encoding="utf-8")

    removed_roots = []

    class _FakeProjects:
        def remove_recent_project(self, root):
            removed_roots.append(Path(root))
            return 1

        def list_open_projects(self):
            return []

        def open_project(self, root):
            raise FileNotFoundError(f"文档损坏或无法验证：{root}/project.json: [Errno 2] No such file or directory")

    service = PermanentDeletionService(_FakeProjects())
    plan = service.preview("project", "", root=str(missing_dir))
    assert plan.fingerprint == _STALE_RECENT_FINGERPRINT
    assert plan.root == str(missing_dir)

    result = service.execute(plan)

    assert result == str(missing_dir)
    assert removed_roots == [missing_dir]
    # Unverified directory contents must NOT be deleted on disk
    assert stray_file.is_file()


def test_no_retry_for_unclassified_permission_error(tmp_path: Path):
    target = tmp_path / "protected.txt"
    target.write_text("keep", encoding="utf-8")
    with patch.object(Path, "unlink", side_effect=PermissionError("denied")) as unlink:
        with pytest.raises(PermissionError):
            permanent_delete.remove_owned_path(target, protected=set())
    assert unlink.call_count == 1
    assert target.is_file()


def test_corrupt_protected_originals_manifest_fails_closed(tmp_path: Path):
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "protected_originals.json").write_text("{invalid", encoding="utf-8")
    source = tmp_path / "original.txt"
    source.write_text("keep", encoding="utf-8")
    with patch("core.source_file_registry.load_source_registry", return_value=()):
        with pytest.raises(ValueError):
            permanent_delete.protected_source_paths(tmp_path)
    assert source.is_file()


def test_missing_descendant_does_not_complete_parent_deletion(tmp_path: Path):
    target = tmp_path / "managed"
    target.mkdir()
    sibling = target / "remaining.txt"
    sibling.write_text("keep until retry", encoding="utf-8")
    finalized = []
    missing_child = target / "vanished.txt"
    error = FileNotFoundError(2, "No such file", str(missing_child))
    with patch("core.source_file_registry.load_source_registry", return_value=()):
        with patch.object(permanent_delete.shutil, "rmtree", side_effect=error):
            with pytest.raises(permanent_delete.FieldProjectOperationError):
                permanent_delete.permanently_delete_paths(
                    tmp_path, [target], key="descendant",
                    finalize=lambda: finalized.append(True),
                )
    journal = tmp_path / ".delete_operations" / "descendant.json"
    state = json.loads(journal.read_text(encoding="utf-8"))
    assert state["state"] == "incomplete"
    assert state["completed"] == []
    assert finalized == []
    assert sibling.is_file()


def test_missing_requested_root_is_idempotent(tmp_path: Path):
    target = tmp_path / "absent"
    with patch.object(permanent_delete.shutil, "rmtree") as rmtree:
        permanent_delete.safe_rmtree(target)
    rmtree.assert_not_called()


def test_windows_retry_exhaustion_does_not_report_success(tmp_path: Path):
    target = tmp_path / "locked.txt"
    target.write_text("keep", encoding="utf-8")
    error = PermissionError(13, "sharing violation", str(target))
    error.winerror = 32
    chmod_paths = []
    def denied_chmod(path, _mode):
        chmod_paths.append(Path(path))
        raise OSError("attribute change rejected")
    platform = SimpleNamespace(name="nt", chmod=denied_chmod)
    with patch.object(permanent_delete, "os", platform), \
            patch.object(permanent_delete.time, "sleep"), \
            patch.object(Path, "unlink", side_effect=error) as unlink:
        with pytest.raises(PermissionError, match="sharing violation"):
            permanent_delete.safe_unlink(target)
    assert unlink.call_count == 1 + len(permanent_delete._DELETE_RETRY_DELAYS_S)
    assert chmod_paths == [target] * unlink.call_count
    assert target.is_file()


def test_windows_recursive_callback_retries_only_affected_entry(tmp_path: Path):
    target = tmp_path / "managed"
    target.mkdir()
    child = target / "readonly.txt"
    child.write_text("sample", encoding="utf-8")
    error = PermissionError(13, "read-only", str(child))
    error.winerror = 5
    chmod_paths = []
    platform = SimpleNamespace(name="nt", chmod=lambda path, _mode: chmod_paths.append(Path(path)))
    def simulate_rmtree(path, *, onerror):
        onerror(lambda entry: Path(entry).unlink(), str(child), (type(error), error, None))
        path.rmdir()
    with patch.object(permanent_delete, "os", platform), \
            patch.object(permanent_delete.shutil, "rmtree", side_effect=simulate_rmtree):
        permanent_delete.safe_rmtree(target)
    assert chmod_paths == [child]
    assert not target.exists()


def test_requested_file_removed_during_retry_is_success(tmp_path: Path):
    target = tmp_path / "managed.txt"
    target.write_text("sample", encoding="utf-8")
    real_unlink = Path.unlink
    def vanished(path, *args, **kwargs):
        real_unlink(path, *args, **kwargs)
        raise FileNotFoundError(str(path))
    with patch.object(Path, "unlink", vanished):
        permanent_delete.safe_unlink(target)
    assert not target.exists()
    permanent_delete.safe_unlink(target)


def test_recent_removal_through_real_service_preserves_project(tmp_path: Path):
    from core.field_project_operations import RecentProjectsStore
    from core.field_project_store import FieldProjectStore
    from mygpr.application.project.service import ProjectService
    from mygpr.infrastructure.persistence.field_project_adapter import LegacyFieldProjectRepository

    store = FieldProjectStore.create_empty(tmp_path / "project", name="recent")
    recent_path = tmp_path / "recent.json"
    recent = RecentProjectsStore(recent_path)
    try:
        recent.add(store)
        service = ProjectService(LegacyFieldProjectRepository())
        with patch("core.field_project_operations.default_recent_projects_path", return_value=recent_path):
            assert service.remove_recent_project(store.root) == 1
        assert recent.load() == []
        assert (store.root / FieldProjectStore.MANIFEST_NAME).is_file()
    finally:
        store.close()


def test_integrity_cleanup_removes_only_temporary_entries(tmp_path: Path):
    from core.field_project_store import FieldProjectStore
    from core.project_integrity import ProjectIntegrityAuditor

    store = FieldProjectStore.create_empty(tmp_path / "project", name="staging")
    try:
        orphan_dir = store.root / ".staging-fixture"
        orphan_dir.mkdir()
        (orphan_dir / "content.txt").write_text("temporary", encoding="utf-8")
        orphan_file = store.root / ".fixture.tmp"
        orphan_file.write_text("temporary", encoding="utf-8")
        untouched = store.root / "notes.txt"
        untouched.write_text("keep", encoding="utf-8")
        report = ProjectIntegrityAuditor(store).audit(clean_staging=True, staging_min_age_s=0, persist=False)
        assert not orphan_file.exists() and not orphan_dir.exists()
        assert untouched.is_file()
        assert any(issue.code == "storage.orphan_staging" and issue.repaired for issue in report.issues)
    finally:
        store.close()
