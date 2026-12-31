"""Source-order training-only split and physical address encoding."""

from collections import Counter
from pathlib import Path
import tempfile
import sys
import torch
import numpy as np

from research.reading_windows import build, learning
from equisymbol import window_reader as m
from . import study as s
from .lesson import ROOT, Lesson
from .study import c


def all_cases():
    for d in s.DOMAINS:
        for j, x in enumerate(s.raw(d, "train", labels=True)):
            yield d, j, x


def assemble():
    keep = {s.norm(x["context"]) for k, i, x in all_cases() if s.cal(k, x["title"])}
    train = []
    inventory = Counter()
    for k, i, x in all_cases():
        inventory["published"] += 1
        if s.cal(k, x["title"]):
            inventory["calibrate"] += 1
            continue
        if s.norm(x["context"]) in keep:
            inventory["shared"] += 1
            continue
        q = s.previous.address(x["question"])
        page = s.previous.address(x["context"])
        if not (1 <= len(q) <= m.QUESTION and 1 <= len(page) <= m.PAGE):
            inventory["bounds"] += 1
            continue
        answerable = bool(s.answers(x))
        sites = [(a, b) for a, b in s.sites(x) if b - a <= m.INTERVAL]
        assert not sites or answerable
        # Old encoding ABI marks absence of a target *address*. Classes live in
        # a separate vector. A long answer is a positive in the actual loss.
        inventory["located" if sites else "weak" if answerable else "negative"] += 1
        train.append(
            dict(
                passage=page,
                question=q,
                sites=sites,
                absent=not sites,
                answerable=answerable,
                language="en",
                collection=k,
                key=c.digest(f"{k}/{i}/{x['id']}"),
            )
        )
    assert inventory["published"] == 7667
    return train, inventory


def main(plan):
    assert plan == s.PLAN
    tic, b = s.begin(
        "course",
        s.ROOT / "course.py",
        s.ROOT / "lesson.py",
        s.previous.ROOT / "study.py",
        "research/visual_evidence/project.py",
        "research/visual_language/cache.py",
        "radial/stream_attention_transfer.py",
        "radial/ilm/paper.py",
        "equisymbol/phrase_runs.cpp",
        *learning.files(),
    )
    torch.set_num_threads(1)
    b.update(c.pins(s.archive(d, "train") for d in s.DOMAINS))
    train, inv = assemble()
    print(inv, flush=True)
    vals = {g for r in train for g in r["question"] + r["passage"]}
    assert not ROOT.exists()
    with tempfile.TemporaryDirectory(dir=s.WORK) as tmp:
        root = Path(tmp) / "practice"
        root.mkdir()
        ids, ink, lex, addr = build.table(vals, root)
        geometry = build.geometry()
        np.save(root / "geometry.npy", geometry)
        np.save(
            root / "answerable.npy",
            np.array([r["answerable"] for r in train], np.bool_),
        )
        data = build.encode(train, root / "train", ids, lex, addr, geometry)
        root.rename(ROOT)
    files = c.pins(sorted(p for p in ROOT.rglob("*") if p.is_file()))
    lesson = Lesson(dict(files=files), "train", device="cpu")
    sets = [lesson.plan(e) for e in range(4)]
    total = sum(map(len, sets))
    assert lesson.n == len(train) == data["questions"]
    # The earlier encoder's 'absent' means no exact site, including weak positives.
    s.finish(
        "course",
        tic,
        b,
        files=files,
        partition=dict(inv),
        geometry=data,
        ink=ink,
        steps=total,
        order=c.digest("".join(x["key"] for x in train)),
        seed=learning.s.SEED,
        passes=[learning.digest(y) for y in sets],
        visits=4 * lesson.n,
    )


if __name__ == "__main__":
    main(sys.argv[1])
