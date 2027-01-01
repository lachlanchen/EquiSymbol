"""Project only the training fold into the released reader's glyph runs."""

from contextlib import ExitStack
from pathlib import Path
import sys
import os
import tempfile

import numpy as np

from equisymbol import phrase_runs as runs, visual_grid as g
from research.open_reading import course as original, reserve as r
from . import study as s, sources
from .study import c, old


def lexicon():
    export = old.read("export", s.EXPORTED)
    learned = old.read("reader", export["reader"])
    base = old.read("course", learned["course"])
    assert base["reservation"] == export["reservation"] == s.PAGES
    dic = c.read(old.file(base, original.TRIE))
    return dic, base, learned, export


def project(rows, grid, lex, buffers):
    start = total = over = missing = n = pairs = 0
    prompts = []
    sizes = []
    cuts = []
    mates = []
    target = []

    def flush():
        nonlocal total, over
        shape = np.concatenate(prompts)
        result = lex.group(shape, np.asarray(sizes, "<u2"))
        assert (result.owners & 1023).max() < result.words.shape[-1]
        assert result.lengths.min() >= 6 and (result.words[:, 0] == 0).all()
        for k, x in (
            ("shape", shape),
            ("runs", result.words),
            ("owners", result.owners),
            ("length", result.lengths),
            ("entries", np.asarray(cuts, dtype=original.INDEX)),
            ("mates", np.asarray(mates, dtype="<u4")),
            ("gold", np.asarray(target, dtype="<i4")),
        ):
            buffers[k].write(x.tobytes())
        total += int(result.lengths.sum())
        over += int((result.lengths > 512).sum())
        for k in (prompts, sizes, cuts, mates, target):
            k.clear()

    for row in rows:
        items = row["items"]
        p = row["p"]
        if len(items) == 2:
            if [x["yes"] for x in items] != [True, False]:
                raise ValueError("Mixed pair order")
            mates.append((n, n + 1))
            pairs += 1
        else:
            assert len(items) == 1
        for item in items:
            q = item["q"]
            code = np.fromiter((grid.codes.get(x, 0) for x in q + p), "<u2")
            missing += int((code == 0).sum())
            assert len(code) == len(q) + len(p) <= 960
            buffers["geometry"].write(original.layout(code, len(q)).tobytes())
            prompts.append(code)
            sizes.append((len(q), len(p)))
            cuts.append((s.ORIGINS.index(row["lang"]), start, len(q), len(p), n, 1))
            target.append(int(item["yes"]))
            start += len(code)
            n += 1
        if len(prompts) >= 4096:
            flush()
            print("project", n, start, flush=True)
    if prompts:
        flush()
    return dict(
        questions=n,
        cells=start,
        runs=total,
        pairs=pairs,
        oversize_positions=over,
        unknown=missing,
    )


def main(pin):
    t, b = s.begin(
        "course",
        s.R / "course.py",
        s.R / "sources.py",
        old.R / "course.py",
        old.R / "corpus.py",
        *original.SOURCES,
        c.check(s.path("reservation"), pin),
    )
    plan = s.read("reservation", pin)
    dic, base, _, _ = lexicon()
    grid = g.Grid.load(
        old.W / r.GRID, old.read("reservation", s.PAGES)["files"][r.GRID]
    )
    lex = runs.Lexicon(dic["keys"], dic["scores"])
    with tempfile.TemporaryDirectory(dir=s.W) as scratch:
        folder = Path(scratch)
        with ExitStack() as stack:
            streams = {
                k: stack.enter_context((folder / k).open("wb"))
                for k in original.FILES
                if k != "features"
            }
            coverage = project(s.rows(plan, sources.TRAIN), grid, lex, streams)
        n = coverage["questions"]
        assert (
            n == plan["training"]
            and (folder / "entries").stat().st_size == original.INDEX.itemsize * n
        )
        assert (folder / "runs").stat().st_size == n * runs.WIDTH * 2
        assert (folder / "geometry").stat().st_size == coverage["cells"] * 18
        files = {}
        for name in streams:
            os.link(folder / name, s.W / name)
            files[name] = c.sha(s.W / name)
    s.finish(
        "course",
        t,
        b,
        reservation=pin,
        files=files,
        lexicon=base["lexicon"],
        inherited_features=base["files"]["features"],
        method=lex.compilation,
        coverage=coverage,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
