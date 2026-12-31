"""Isolate independent spatial UI tasks while preserving error reporting."""
from contextlib import contextmanager
from collections.abc import Callable, Iterator


@contextmanager
def isolated_task(on_error: Callable[[Exception], None]) -> Iterator[None]:
    """Report an unexpected task error without aborting other independent tasks."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - GUI task boundary must report failures
        on_error(exc)
