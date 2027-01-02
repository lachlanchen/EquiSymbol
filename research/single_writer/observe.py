"""Observe opens on the real weight files, including native readers."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import ctypes
import os
import struct

INDIVIDUAL = (
    "answer-runs/residual.safetensors",
    "phrase-ink/residual.safetensors",
    "written-numbers/work.safetensors",
    "written-numbers/number.safetensors",
)
OPEN = 0x20
HEADER = struct.Struct("iIII")


def number(result):
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


@contextmanager
def restore_opens(folder, common, others=INDIVIDUAL):
    # Linux reports by inode, even for opens by a native library or a hard link.
    lib = ctypes.CDLL(None, use_errno=True)
    lib.inotify_init1.argtypes = [ctypes.c_int]
    lib.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    fd = number(lib.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK))
    try:
        watching = {}
        notes = Counter()
        for name in (common, *others):
            path = Path(folder) / name
            idx = number(lib.inotify_add_watch(fd, os.fsencode(path), OPEN))
            if idx in watching:
                raise ValueError("Distinct weights required")
            watching[idx] = name
        yield notes
        while True:
            try:
                raw = os.read(fd, 65536)
            except BlockingIOError:
                break
            i = 0
            while i < len(raw):
                w, m, _, length = HEADER.unpack_from(raw, i)
                if w not in watching or m != OPEN:
                    raise OSError("Dropped or unidentifiable file event")
                notes[watching[w]] += 1
                i += HEADER.size + length
            assert i == len(raw)
        if not notes[common] or any(notes[k] for k in others):
            raise RuntimeError("Restore isolation failed", dict(notes))
    finally:
        os.close(fd)
