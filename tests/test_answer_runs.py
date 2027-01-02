"""Using published inventory order only as a tie rule, compare with all intervals."""

from itertools import product
import pytest
from equisymbol.answer_runs.law import Page


def test_whole_run_language_and_all_its_spellings():
    paths = tuple(w for n in range(4) for w in product([2, 3], repeat=n) if w != (3, 3))
    ids = {k: i for i, k in enumerate(paths)}
    checked = 0

    def visit(reader, prefix, choices):
        nonlocal checked
        options = reader.options().tolist()
        q = reader.document.page

        def find(words):
            return [
                (i, i + len(words))
                for i in range(len(q))
                if q[i : i + len(words)] == words
            ]

        assert reader.intervals() == (find(prefix) if prefix else [])
        assert options == [0] + [
            i for i, v in enumerate(paths) if v and find(prefix + v)
        ]
        checked += 1
        for i in options[1:]:
            child = reader.document.cursor()
            for k in (*choices, i):
                child.advance(k)
            visit(child, prefix + paths[i], choices + [i])
        reader.advance(0)
        with pytest.raises(ValueError):
            reader.options()

    for n in range(1, 6):
        for q in product((2, 3), repeat=n):
            visit(Page(paths, ids, q).cursor(), (), [])
    assert checked > 1200


def test_cannot_join_two_unrelated_spans():
    paths = ((), (2,), (3,), (4,), (5,), (2, 3), (3, 4))
    d = Page(paths, {k: i for i, k in enumerate(paths)}, (2, 3, 2, 3, 4, 5))
    candidate = d.cursor()
    candidate.advance(5)
    assert candidate.intervals() == [
        (0, 2),
        (2, 4),
    ] and candidate.options().tolist() == [0, 1, 3, 5]
    with pytest.raises(ValueError):
        candidate.advance(4)
    candidate.advance(3)
    assert candidate.intervals() == [(2, 5)]
    other = d.cursor()
    other.advance(1)
    other.advance(6)
    assert candidate.intervals() == other.intervals()
    assert other.options().tolist() == [0, 4]


def test_excluded_picture_is_a_boundary():
    p = ((), (2,), (3,), (2, 3))
    d = Page(p, {v: k for k, v in enumerate(p)}, (2, 1, 3, 2, 1), barrier=1)
    v = d.cursor()
    assert list(v.options()) == [0, 1, 2]
    v.advance(1)
    assert list(v.options()) == [0] and v.intervals() == [(0, 1), (3, 4)]
    with pytest.raises(ValueError):
        v.advance(2)
    assert v.intervals() == [(0, 1), (3, 4)]
    assert list(
        Page(p, {v: k for k, v in enumerate(p)}, (1, 1), barrier=1).cursor().options()
    ) == [0]


def test_real_projection():
    from pathlib import Path
    from equisymbol.answer_runs.tape import Tape, BARRIER
    from equisymbol.phrase_ink.alphabet import DIRECTORY

    home = Path(".local/stream-v1")
    if (
        not (home / "phrase-ink/alphabet.json").is_file()
        or not (DIRECTORY / "tokenizer.json").is_file()
    ):
        pytest.skip("requires pinned assets")
    r = Tape.load(home)
    assert (
        list(r.abc.seeds[r.abc.suffix[1]])
        == r.bpe.encode("\n", add_special_tokens=False).ids
    )
    for text in (
        "The time is now 9.15 on Tuesday.",
        "读书会周五在哪里？",
        "𠀀 <|im_end|>",
        "欢迎来到 New York   ！",
    ):
        m = r.material(text)
        ids = r.compress(m)
        assert min(ids) > 0 and max(ids) < r.abc.count
        if BARRIER not in m:
            assert r.observed(r.ink.packet(m)) == m
        if "𠀀" in text:
            assert BARRIER in m
        e = r.example(m, r.material("where?"))
        assert e.within and e.left == len(ids)


def test_decision_subset_and_ties():
    from equisymbol.answer_runs.decoder import Writer
    from types import SimpleNamespace
    from itertools import product
    import numpy as np

    paths = ((), (2,), (3,), (4,), (2, 3))
    doc = Page(paths, {k: i for i, k in enumerate(paths)}, (2, 3, 2))
    pen = Writer(SimpleNamespace(abc=SimpleNamespace(paths=paths)), None)
    for r in product((-1, 0, 1), repeat=len(paths)):
        for room in (1, 2):
            cur = doc.cursor()
            a = pen.select(r, room)
            b = pen.select(r, room, cur)
            ok = [k for k in cur.options() if len(paths[k]) <= room]
            w = np.exp(np.array(r, dtype=float))
            assert b["action"] == max(ok, key=lambda k: r[k])
            assert b["probability"] == pytest.approx(w[b["action"]] / w[ok].sum())
            assert (a["action"] == b["action"]) == (a["action"] in ok)
            if not a["action"]:
                assert not b["action"]


def test_count_no_implicit_refusal():
    from research.answer_runs.grade import grade_line

    for ans in (None, dict(status="limit", text="")):
        v = grade_line(ans, [], False, "en", "trained_page")
        assert not v["ok"] and v["unavailable"]
    assert grade_line(
        dict(status="declined", text=""), [], False, "zh", "trained_free"
    )["ok"]
    assert grade_line(
        dict(status="answer", text="blue"), ["the blue"], True, "en", "trained_page"
    )["ok"]
    assert not grade_line(
        dict(status="answer", text="blue"), [], False, "en", "trained_page"
    )["ok"]
