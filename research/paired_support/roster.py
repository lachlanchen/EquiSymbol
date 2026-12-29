"""Recover the exact stored visual geometry. Recount retained training identities."""

import subprocess
import json
import numpy as np
from pathlib import Path
from . import study as s
from .study import c, q, project

COLD = Path(
    ".local/storage_cleanup_20261223/cold/visual-evidence/course/train/layout.zst"
)
SHA = "d961d83890cdd864f44f964ba2422e57b9450810ce6df567b6f7ad6b06e48f68"
TRAIN = "groups.npz"


def recover():
    old = json.loads((c.BASE / "visual-evidence/projection.json").read_bytes())
    dst = project.BASE / "train/layout"
    key = old["files"]["train/layout"]
    c.check(COLD, SHA)
    if not dst.exists():

        def write(f):
            subprocess.run(
                ["zstd", "-q", "-d", "-c", "--", str(COLD)], check=True, stdout=f
            )
            f.flush()
            c.check(Path(f.name), key)

        c.install(dst, write)
    assert not dst.is_symlink()
    c.check(dst, key)
    return dict(key=key, compressed=SHA, bytes=dst.stat().st_size)


def grouping():
    docs = q.verify(s.SOURCE)
    files = q.base.dataset(q.COURSE)
    assert files["calibration"].shape == (658,)
    labels, _, _ = q.lesson_rows()
    with np.load(
        c.check(q.PRIVATE / "schedule.npz", docs["files"]["schedule.npz"]),
        allow_pickle=False,
    ) as f:
        kept = np.unique(f["separated"]).astype("i8")
    assert np.array_equal(kept, np.flatnonzero(labels[:, 2] == 0))
    names = {}
    rows = []
    digest = c.read(q.sources.OUT, q.base.POP)
    for r in project.rows("train", digest):
        p = r["passage"]
        rows.append(names.setdefault(p, len(names)))
    pages = np.array(rows, np.int32)
    assert len(labels) == len(pages)
    counts = {}
    for j in (0, 1):
        take = kept[labels[kept, 0] == j]
        pos = take[labels[take, 1] == 0]
        neg = take[labels[take, 1] == 1]
        common = set(pages[pos]) & set(pages[neg])
        assert len(pos) and len(neg)
        counts[("en", "zh")[j]] = dict(
            n=len(take),
            positive=len(pos),
            absent=len(neg),
            pages=len(np.unique(pages[take])),
            common=len(common),
        )
    return counts, dict(
        kept=kept, language=labels[:, 0], absence=labels[:, 1], group=pages
    )


def main():
    t, b = s.begin("roster", s.R / "roster.py", *s.corpus())
    meta = recover()
    a, docs = s.previous()
    assert a["packages"] and docs["files"]
    counts, arrays = grouping()
    saved = c.install(s.W / TRAIN, lambda f: np.savez(f, **arrays))
    print(counts, flush=True)
    s.end(
        "roster",
        t,
        b,
        recovered=meta,
        groups=counts,
        total=len(arrays["group"]),
        retained=len(arrays["kept"]),
        files={TRAIN: saved},
    )


if __name__ == "__main__":
    main()
