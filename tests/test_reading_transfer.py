"""Article-level transfer checks with constructed text and native pixels."""

import random
from collections import Counter
import numpy as np

from research.reading_transfer import sources as s, corpus as c, overlap
from research.stream_exam_kit import save_rows


def test_runs_exact_and_never_cross_boundaries():
    r = random.Random(51)

    def fresh():
        return "".join(r.choices("𠀕ab水12", k=r.randrange(45, 150)))

    refs = [fresh() for j in range(249)]
    x = overlap.Runs(refs)
    candidates = [fresh() for j in range(100)]
    for value in refs:
        candidates.extend([value[:47], value[-47:], value[:46], "Z" + value + "垂"])
    candidates.extend([a[-28:] + b[:28] for a, b in zip(refs, refs[1:], strict=False)])
    known = {w[i : i + 47] for w in refs for i in range(len(w) - 46)}
    for query in candidates:
        assert x.hit(query) == any(query[j : j + 47] in known for j in range(len(query) - 46))


def test_original_spans_and_overlapping_answers():
    stats = Counter()
    assert s.addressed("蜀bbb水", [("bb", 1, 3), ("b", 0, 1), ("蜀", 0, 1), ("bb", 2, 4)], stats) == [
        (0, 1),
        (1, 3),
        (2, 4),
    ]
    assert stats == {"annotations": 4, "mismatched": 1}
    assert s.section("abc", "X", [], "uid") is None
    assert s.section("abc", "X" * 960, [(0, 1)], "uid") is None


def test_contiguous_windows():
    doc = "x" * 1121 + "end"
    for offset in [0, 35, 410, 1120, 1121]:
        at, p, gold = s.section(doc, "𠮷?", [(offset, offset + 3)], "uid")
        assert at in (0, len(doc) - 958)
        assert p == doc[at : at + 958]
        assert gold == [(offset - at) * 96 + 2]
    assert s.ranges(20, 9) == [0, 4, 8, 11]
    assert s.ranges(12, 2) == list(range(11))


def test_shared_ink_in_different_locations():
    p = "west, east, northwest"
    area, words = c.coverage(p, [3])
    assert words == {"west"} and area.bit_count() == 8

    def ask(q, i, n):
        return (0, q, *c.coverage(p, [96 * i + n - 1]), 0)

    assert not c.pairable(ask("x", 0, 4), ask("y", 12, 9))
    assert not c.pairable(ask("x", 0, 4), ask("x", 6, 4))
    assert c.pairable(ask("x", 0, 4), ask("y", 6, 4))


def test_real_press_and_pair_projection(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "ROWS", tmp_path / "rows.gz")
    rows = [
        s.output("CMRC", str(i), i, q, "水𠀕 ab", [start * 96], 0, "demo")
        for i, (start, q) in enumerate([(0, "木？"), (1, "水？"), (3, "a")])
    ]
    seal = save_rows(c.ROWS, rows)
    x = c.project(seal)
    a = np.fromfile(tmp_path / "index", c.FORMAT)
    assert x["pairs"] == 1 and x["rows"] == 3 and x["cells"] == 20
    assert len(a) == 3 and a["q"].tolist() == [2, 2, 1]
    assert x["paired_questions"]["CMRC"] == 2
    assert np.fromfile(tmp_path / "sites", "<u4").tolist() == [0, 96, 288]
