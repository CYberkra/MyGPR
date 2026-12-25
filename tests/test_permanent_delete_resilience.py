#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for Windows read-only/locked file deletion and unavailable project cleanup."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from unittest.mock import patch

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
            raise PermissionError(13, "Access is denied", str(self))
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

    class _FakeProjects:
        def list_open_projects(self):
            return []

        def open_project(self, root):
            raise FileNotFoundError(f"文档损坏或无法验证：{root}/project.json: [Errno 2] No such file or directory")

    service = PermanentDeletionService(_FakeProjects())
    plan = service.preview("project", "", root=str(missing_dir))
    assert plan.fingerprint == _STALE_RECENT_FINGERPRINT
    assert plan.root == str(missing_dir)

    removed_roots = []

    class _FakeRecentStore:
        def remove(self, path):
            removed_roots.append(Path(path))
            return 1

    with patch("core.field_project_operations.RecentProjectsStore", return_value=_FakeRecentStore()):
        result = service.execute(plan)

    assert result == str(missing_dir)
    assert removed_roots == [missing_dir]
    # Unverified directory contents must NOT be deleted on disk
    assert stray_file.is_file()
