"""Project only the authenticated training subset for both learning rules."""

from pathlib import Path
import tempfile
import sys
import torch
import numpy as np

from research.reading_windows import build, learning
from . import study as s
from .lesson import ROOT, Lesson
from .study import c
from . import source


def main(plan):
    assert plan == s.PLAN
    tic, b = s.begin(
        "course",
        s.ROOT / "course.py",
        s.ROOT / "lesson.py",
        s.ROOT / "source.py",
        source.infile("train"),
        c.check(source.sources.OUT, s.COURSE),
        "research/visual_evidence/project.py",
        "research/visual_evidence/sources.py",
        "research/visual_language/cache.py",
        "radial/stream_attention_transfer.py",
        "radial/ilm/paper.py",
        "equisymbol/phrase_runs.cpp",
        *learning.files(),
    )
    torch.set_num_threads(1)
    train, inv = source.assemble(True)
    print(inv, flush=True)
    vals = {g for r in train for g in r["question"] + r["passage"]}
    assert not ROOT.exists()
    with tempfile.TemporaryDirectory(dir=s.WORK) as tmp:
        root = Path(tmp) / "practice"
        root.mkdir()
        ids, ink, lex, addr = build.table(vals, root)
        geometry = build.geometry()
        np.save(root / "geometry.npy", geometry)
        data = build.encode(train, root / "train", ids, lex, addr, geometry)
        root.rename(ROOT)
    files = c.pins(sorted(p for p in ROOT.rglob("*") if p.is_file()))
    lesson = Lesson(dict(files=files), "train", device="cpu")
    sets = [lesson.plan(e) for e in range(3)]
    total = sum(map(len, sets))
    assert lesson.n == len(train) == data["questions"] == data["sites"]
    s.finish(
        "course",
        tic,
        b,
        files=files,
        partition=inv,
        geometry=data,
        ink=ink,
        steps=total,
        order=c.digest("".join(x["key"] for x in train)),
        seed=learning.s.SEED,
        passes=[learning.digest(y) for y in sets],
        visits=3 * lesson.n,
    )


if __name__ == "__main__":
    main(sys.argv[1])
