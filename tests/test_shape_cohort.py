from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from research.repeated_shapes import emit, check, grade
from equisymbol import repeated_shapes as r


def test_recount_edits():
    letters = "開!𠮷\ufffc"
    words = ["".join(p) for n in range(4) for p in product(letters, repeat=n)]
    words += ["字" * 92 + "字形開" * 5, "甲字" + words[4] * 113]
    for a, b in product(words, repeat=2):
        assert check.distance(a, b) == grade.old.pixel.Levenshtein.distance(a, b)


def test_complete_votes():
    rows = {}
    candidates = []
    for i in range(5):
        x = np.full(r.gl.N, 3 * r.CAP, dtype=np.int32)
        x[i // 2] = 0
        x[8] = r.CAP // 2
        x[9] = r.CAP
        v = r.vote(i, b"a", r.gl.EXT + i // 2, x)
        candidates.append(v)
        rows[id(v)] = np.minimum(x, r.CAP)
    rectangle = emit.Rectangle([SimpleNamespace(complete=rows)])
    assert r.optima(candidates) == rectangle(candidates) == {r.gl.EXT + 8}
    assert rectangle(candidates[:4]) == {r.gl.EXT + k for k in (0, 1, 8)}
    assert rectangle.calls == 2 and rectangle.marks == 9


def test_keep_optical_failures():
    fields = ["bad scan", "blank", "no ink"]
    outputs, memo, dense = emit.triple(fields, None)
    for j, x in enumerate(fields):
        assert outputs[j] == dict.fromkeys(r.MODES, x)
        assert all(memo[k][j] is None for k in r.MODES)
    assert dense.calls == 0


def test_acceptance_on_each_face():
    def fixture():
        meta = {
            "all": {
                k: [0.2, 0.01, 0.32] for k in ["exact", "located", "edit_reduction"]
            },
            "views": {
                face: {"exact": [0.1], "edit_reduction": [0.08]} for face in ("a", "b")
            },
        }
        return meta

    example = {"shared_vs_" + m: fixture() for m in ("local", "shift", "other")}

    def approve():
        report = {"differences": {"intact": example}}
        report["decision"] = grade.decision(report["differences"])
        return check.approve(report)

    assert approve()
    example["shared_vs_local"]["views"]["b"]["edit_reduction"][0] = 0
    assert approve()
    example["shared_vs_local"]["views"]["a"]["exact"][0] = 0
    assert not approve()
    example["shared_vs_local"] = fixture()
    example["shared_vs_shift"]["all"]["located"][1] = 0
    assert not approve()
    example["shared_vs_shift"] = fixture()
    example["shared_vs_other"]["all"]["exact"][1] = 0
    assert not approve()


def test_malformed_label():
    with pytest.raises(ValueError):
        r.Vote(3, b"same", r.gl.EXT + r.gl.N, {r.gl.EXT + r.gl.N: r.CAP})
