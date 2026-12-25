#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for Windows read-only/locked file deletion and unavailable project cleanup."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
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
