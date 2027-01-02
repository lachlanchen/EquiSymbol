"""Keep both training pages for each question pair, with exact coordinates."""

from collections import Counter
from itertools import chain
import sys

import numpy as np
from equisymbol.reading_marks import field
from equisymbol.visual_grid import Grid
from research.mixed_intervals import study as mi, course as prior
from research.mixed_quotes import course as original
from research.open_reading import study as old, reader, reserve, course
from . import study as s
from .study import c

INDEX = "index.gz"
MODES = s.LABELS[1:]
FILES = {m: m + ".npz" for m in MODES}
SOURCES = [
    s.R / "course.py",
    s.R / "study.py",
    old.R / "reader.py",
    old.R / "study.py",
    old.R / "course.py",
    old.R / "reserve.py",
    "equisymbol/visual_grid.py",
    "radial/stream_pointer_vision.py",
    "radial/ilm/tokens.py",
    "radial/stream_selection_input.py",
    *reader.SOURCES,
    c.check(old.path("reader"), s.PARENT),
]


def materials():
    model = old.read("reader", s.PARENT)
    papers = old.read("reservation", model["reservation"])
    state = old.read("course", model["course"])
    grid = Grid.load(old.W / reserve.GRID, papers["files"][reserve.GRID])
    trie = c.read(old.file(state, course.TRIE))
    assert len(trie["keys"]) == state["lexicon"]["size"]
    return field.Input(grid, trie), model


def targets(raw, d, tiles, label):
    which = original.placement(raw["key"])
    spans = raw["spans"]
    draw, keep = raw["answers"][which], raw["answers"][1 - which]
    assert raw["ordinal"] == label["n"] and c.digest(d["key"]) == label["key"]
    assert which == label["role"] and raw["lang"] == label["lang"] == d["lang"]
    text = original.literal(d["page"])
    mixed, loc, t = original.interleave(d["page"], spans, tiles, keep)
    assert len(mixed) == label["glyphs"] and 1 <= len(loc) == len(tiles) - 1 <= 3
    for i, j in t.items():
        assert mixed.reading.cells[j] == mixed.original.cells[j] == tiles[i]
    paper = [spans[i] for i in raw["answers"]]
    edited = label["interval"]
    x = t[draw]
    assert edited[which] == [x, x + 1]
    for i, (left, right) in enumerate(paper):
        assert [left, right] == list(d["questions"][i]["sites"][0])
        assert text.select(left, right) == original.literal(d["page"][left:right])
    a, b = edited[1 - which]
    assert (a, b) == prior.adjusted(spans, keep) and mixed.select(a, b) == text.select(
        *spans[keep]
    )
    return ((text, paper), (mixed, edited))


def prepare(engine, raw, d, tiles, label):
    pages = targets(raw, d, tiles, label)
    questions = [original.literal(entry["ask"]) for entry in d["questions"]]
    if max(map(len, questions)) + max(len(v[0]) for v in pages) > field.LIMIT:
        return None, "length"
    if max(b - a for _, cuts in pages for a, b in cuts) > field.INTERVAL:
        return None, "width"
    out = {}
    for mode, (page, cuts) in zip(MODES, pages, strict=True):
        rows = [
            (engine.encode(page, question), field.region(*cut))
            for question, cut in zip(questions, cuts, strict=True)
        ]
        assert len(rows) == 2 and rows[0][1] != rows[1][1]
        if mode == "mixed":
            for row, _ in rows:
                pos = cuts[label["role"]][0]
                assert row.keys[row.q + pos] == 0
        out[mode] = rows
    return out, None


def arrays(pairs):
    records = list(chain.from_iterable(pairs))
    index = np.array(
        [[r.q, r.p, len(r.words), len(r.unknown), gold] for r, gold in records],
        dtype="<i4",
    )
    fields = {
        k: np.concatenate([getattr(r, k) for r, _ in records])
        for k in ("keys", "words", "owners", "geometry", "unknown")
    }
    return dict(index=index, **fields)


def load_paired(a):
    ix, keys, owners, words, geometry, unknown = (
        a[k] for k in ("index", "keys", "owners", "words", "geometry", "unknown")
    )
    assert ix.ndim == 2 and ix.shape[1] == 5 and len(ix) % 2 == 0
    assert (
        ix.dtype == np.int32
        and keys.dtype == owners.dtype == words.dtype == np.uint16
        and geometry.dtype == unknown.dtype == np.uint8
    )
    assert keys.shape == owners.shape == (int(ix[:, :2].sum()),)
    assert geometry.shape == (len(keys), 18) and unknown.shape == (
        int(ix[:, 3].sum()),
        32,
        32,
    )
    assert words.shape == (int(ix[:, 2].sum()),)
    result = []
    i = j = k = 0
    for q, p, r, u, g in ix.tolist():
        m = i + q + p
        assert 0 < q and 0 < p and q + p <= field.LIMIT and r > 0 and u >= 0
        assert int((keys[i:m] == 0).sum()) == u and (owners[i:m] & 1023).max() < r
        assert field.region(*field.cut(g, 0, p)) == g
        item = field.Row(
            q,
            p,
            keys[i:m],
            words[j : j + r],
            owners[i:m],
            geometry[i:m],
            unknown[k : k + u],
        )
        result.append((item, g))
        i, j, k = m, j + r, k + u
    pairs = list(zip(result[::2], result[1::2], strict=True))
    for (a, g), (b, h) in pairs:
        assert a.p == b.p and g != h and np.array_equal(a.keys[a.q :], b.keys[b.q :])
    return pairs


def main(pin):
    assert pin == s.PAIRS
    t, b = s.begin(
        "course",
        *SOURCES,
        *prior.CODE,
        c.check(
            s.A / "training-images.md",
            "b5522df53e12ef0bb552e8b3e5ff7bd0dd57dc9276a429d24ae7322ffa86e341",
        ),
        c.check(mi.path("course"), pin),
        "tests/test_reading_marks.py",
    )
    former = mi.read("course", pin)
    labels = {item["n"]: item for item in mi.rows(former, prior.TARGETS)}
    assert len(labels) == former["pairs"] == 3472
    engine, model = materials()
    seen = []
    samples = {m: [] for m in MODES}
    failures = Counter()
    before, after = Counter(), Counter()
    for j, (raw, d, _, tiles) in enumerate(original.examples()):
        label = labels.pop(raw["ordinal"])
        before[len(tiles) - 2] += 1
        prepared, reason = prepare(engine, raw, d, tiles, label)
        if reason:
            failures[reason + "_" + label["lang"]] += 1
            continue
        for key, values in prepared.items():
            samples[key].append(values)
        after[len(tiles) - 2] += 1
        seen.append(label)
        if j % 400 == 0:
            print(j, len(seen), failures, flush=True)
    languages = Counter(v["lang"] for v in seen)
    assert before == {0: 1156, 1: 1173, 2: 1143}
    assert not labels and len(seen) + sum(failures.values()) == 3472
    assert (
        len(seen) >= 3000
        and set(languages) == {"en", "zh"}
        and min(languages.values()) >= 1300
    )
    stats = {}
    files = {INDEX: c.rows(s.W / INDEX, seen)}
    for mode, paired in samples.items():
        filename = FILES[mode]
        data = arrays(paired)
        files[filename] = c.install(
            s.W / filename, lambda f: np.savez_compressed(f, **data)
        )
        with np.load(s.W / filename, allow_pickle=False) as prior_data:
            assert set(prior_data.files) == set(data)
            assert all(np.array_equal(data[k], prior_data[k]) for k in data)
            assert len(load_paired(prior_data)) == len(seen)
        stats[mode] = dict(
            glyphs=len(data["keys"]),
            unknown=len(data["unknown"]),
            runs=len(data["words"]),
            max=int(data["index"][:, :2].sum(1).max()),
        )
    print(languages, failures, stats, flush=True)
    s.finish(
        "course",
        t,
        b,
        supervision=pin,
        parent=s.PARENT,
        initial=model["terminal"],
        inventory=model["inventory"],
        files=files,
        examples=2 * len(seen),
        pairs=len(seen),
        languages=languages,
        excluded=failures,
        views=stats,
        distractors={"before": dict(before), "after": dict(after)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
