"""Restore exactly the registered page tensor, without touching the word crops."""

from contextlib import ExitStack
import os
from pathlib import Path
from subprocess import run
from tempfile import NamedTemporaryFile
from time import perf_counter
import sys

import numpy as np

from research.question_change import paths as check
from research.emit_stream_inline import receipt
from . import course as c

APP = "fe23ec3f3f4e741b0560ffc2e9401d3b13fb0e5f454586d7af9da26081b4f2cc"
ARCHIVE = Path(
    ".local/storage_cleanup_20261223/cold/form-queries/training/pages.npy.zst"
)
RELEASE = c.d.HERE / "restore.json"


def rebuild(dest):
    pages = c.d.open_rows(c.MATERIAL, c.d.TRAIN)
    data = np.lib.format.open_memmap(
        dest, mode="w+", dtype=np.uint8, shape=(len(pages), c.q.SIDE, c.q.SIDE)
    )
    with ExitStack() as stack:
        archives = {}
        for i, row in enumerate(pages):
            assert row["split"] == "train"
            im = c.read_page(row, archives, stack)
            data[i] = c.v.Square.for_size(*im.size).plane(im)
    data.flush()


def main(pin):
    start = perf_counter()
    root = c.bounds(6, False)
    check.check(c.d.HERE / "application.md", APP)
    if RELEASE.exists():
        raise FileExistsError(RELEASE)
    spec = check.read(c.OUT, pin)
    assert c.binding(c.TRAINING) == spec["bindings"]
    for path in (c.ARRAYS, c.STRIPS):
        check.check(path, spec["files"][path.name])
    page = c.PAGES
    sha = spec["files"][page.name]
    source = "existing"
    archive = None
    if not page.exists():
        with NamedTemporaryFile(dir=page.parent) as tmp:
            if ARCHIVE.is_file() and not ARCHIVE.is_symlink():
                archive = c.d.sha(ARCHIVE)
                run(["zstd", "-dcq", str(ARCHIVE)], stdout=tmp, check=True)
                source = "archive"
            else:
                rebuild(tmp.name)
                source = "source"
            tmp.flush()
            os.fsync(tmp.fileno())
            check.check(Path(tmp.name), sha)
            os.link(tmp.name, page)
    assert c.saved(pin) == spec
    with open(page, "rb") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        assert shape == (1043, 1024, 1024) and not fortran and dtype == np.uint8
    check.save(
        RELEASE,
        dict(
            course=pin,
            application=APP,
            producer=c.d.sha(__file__),
            archive=archive,
            source=source,
            bytes=page.stat().st_size,
            shape=list(shape),
            sha256=sha,
            cost=receipt(root, start),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
