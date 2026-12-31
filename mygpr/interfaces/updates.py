"""Desktop distribution entry points, separate from the scientific backend API."""
from pathlib import Path

from mygpr.infrastructure.updates.configuration import UpdateConfiguration
from mygpr.infrastructure.updates.winsparkle import WinSparkle
from mygpr.infrastructure.updates.source_mirror import Cancelled, SourceRelease, synchronize, validate_directory


def update_configuration(path: Path) -> UpdateConfiguration:
    return UpdateConfiguration.load(path)


def update_client(path: Path) -> WinSparkle:
    return WinSparkle(path)


def installed_source_release(internal: Path, version: str) -> SourceRelease:
    return SourceRelease.installed(internal, version)


def validate_source_directory(directory: Path) -> None:
    validate_directory(directory)


def sync_source_release(release, directory, cancelled, progress):
    try:
        return synchronize(release, directory, cancelled=cancelled, progress=progress)
    except Cancelled:
        return None
