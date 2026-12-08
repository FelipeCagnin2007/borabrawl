"""Coordinate the live encoder and simulation workers across user services."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time


REQUEST = "live-training.request"
WORKERS = "live-training.workers"


def _try_lock(file, mode):
    try:
        fcntl.flock(file, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextmanager
def encoder_reservation(root, *, timeout=8):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / REQUEST).open("ab") as request, (root / WORKERS).open("ab") as workers:
        if not _try_lock(request, fcntl.LOCK_EX):
            raise RuntimeError("Já há um encoder reservado para a live.")
        deadline = time.monotonic() + timeout
        while not _try_lock(workers, fcntl.LOCK_EX):
            if time.monotonic() >= deadline:
                raise RuntimeError("O treino não confirmou a pausa. A live ainda não foi iniciada.")
            time.sleep(.05)
        yield request.fileno(), workers.fileno()


def encoder_requested(root):
    try:
        with (root / REQUEST).open("rb") as request:
            return not _try_lock(request, fcntl.LOCK_SH)
    except FileNotFoundError:
        return False


class TrainingPermit:
    def __init__(self, root):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._request = root / REQUEST
        self._path = root / WORKERS
        self._held = None

    def acquire(self):
        with self._request.open("ab") as request:
            if not _try_lock(request, fcntl.LOCK_SH):
                return False
            if self._held is None:
                file = self._path.open("ab")
                if not _try_lock(file, fcntl.LOCK_SH):
                    file.close()
                    return False
                self._held = file
        return True

    def release(self):
        if self._held is not None:
            self._held.close()
            self._held = None


def group_stopped(group):
    """SIGSTOP must reach the pool children as well as its parent."""
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            status, _, process_group, *_ = path.read_text().rsplit(")", 1)[1].split()
        except (OSError, ValueError, IndexError, UnicodeError):
            continue
        if int(process_group) == group and status not in {"T", "t", "Z", "X"}:
            return False
    return True
