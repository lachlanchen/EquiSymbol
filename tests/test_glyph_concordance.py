from itertools import product
from math import log2

import pytest

from equisymbol.visual_dialogue import glyph_concordance as g
from radial.stream_folio import Folio, Glyph


def test_visual_only():
    def shape(r, t):
        return Glyph(1, 1, bytes([r, 0, 0, 255]), text=t)

    a, b, c = shape(0, "a"), shape(0, "b"), shape(1, "a")
    assert g.shapes(Folio((a,))) == g.shapes(Folio((b,)))
    index = g.Concordance.from_pages([Folio((a,) * 5), Folio((c,))])
    z = index.search(Folio((b,) * 5), [0, 0])
    assert z.winner == 0 and sum(row[4] for row in z.spans) == 5 * 1024
    assert all(row[2] == 0 for row in z.spans)


def test_integer_smoothing_and_ties():
    for n in range(1, 130):
        assert all(g.price(n, i) == round(1024 * log2(n / i)) for i in range(1, n + 1))
    assert g.strength((5, 7, 5, 4)) == (4096, 8192, 4096, 0)
    with pytest.raises(ValueError):
        g.price(4, 5)
    with pytest.raises(ValueError):
        g.strength([1.5])


def test_order_and_repetition():
    idx = g.Concordance(["ab" * 4, "ba" * 4])
    assert idx.select("ab", [0, 0]).scores == (4096, 4096)
    idx = g.Concordance(["abab", "bbaa"])
    c = idx.select("abab", [0, 0])
    assert c.winner == 0 and c.scores[0] > c.scores[1]
    assert idx.select("abab", [0, 0], width=1).scores == (4096, 4096)
    # Disjoint on request; a particular page location can be copied twice.
    idx = g.Concordance(["xyx", "z"])
    k = idx.select("xyxpxyx", [0, 0], bonus=False)
    assert [r[2] for r in k.spans] == [0, 1, 0, 0, 1, 0]
    assert k.scores == (6144, 0)


def test_blank_and_veto():
    idx = g.Concordance(["", "x", ""])
    assert idx.select("", [2, 3, 3]).winner == 1
    assert idx.select("", [3, 4, 4], bonus=False).winner == 0
    assert idx.select("x" * 18, [7, 3, 6]).stable
    assert g.Concordance([""]).select("", [0]).stable
    assert not g.Concordance(["a", "b"]).select("a" * 8, [0, 0]).stable
    with pytest.raises(ValueError):
        idx.select("a", [0])


def test_dynamic_against_exhaustive():
    docs = ["abc", "bbb", "ccba", "cab"]
    idx = g.Concordance(docs)

    def best(q, page):
        if not q:
            return 0
        z = best(q[1:], page)
        for k in range(1, min(len(q), 8) + 1):
            if q[:k] in page:
                weight = min(k, 4) * round(
                    1024 * log2(4 / sum(q[:k] in x for x in docs))
                )
                z = max(z, weight + best(q[k:], page))
        return z

    for q in product("abc", repeat=5):
        item = "".join(q)
        r = idx.select(q, [4] * 4, bonus=False)
        assert r.scores == tuple(best(item, page) for page in docs)
        end = 0
        for i, j, pos, count, w in r.spans:
            assert i >= end
            assert docs[r.winner][pos : pos + j - i] == item[i:j]
            end = j


def test_every_one_cell_edit():
    idx = g.Concordance(["abababc", "bcccb", "abaccc"])
    scores = [1, 3, 1]
    for q in ("abacb", "abababc", "", "a" * 23, "bcb" * 6):
        x = idx.select(q, scores)
        for j in range(len(q) + 1):
            for e in ("", "c", "b"):
                for d in (0, 1):
                    y = idx.select(q[:j] + e + q[j + d :], scores)
                    assert (
                        max(abs(a - b) for a, b in zip(x.scores, y.scores))
                        <= idx.edit_bound
                    )
                    assert not x.stable or x.winner == y.winner


def test_independent_recount():
    from research.glyph_concordance import rank, recount
    import random
    import json

    rng = random.Random(123)
    docs = [tuple(rng.choices(range(5), k=i + 5)) for i in range(12)]
    idx = g.Concordance(docs)
    for t in range(24):
        q = tuple(rng.choices(range(5), k=t))
        v = [rng.randrange(-3, 4) for p in docs]
        for mode in rank.MODES:
            x = rank.score(idx, q, v, mode)
            j = recount.verify(
                q,
                docs,
                idx.posts,
                v,
                mode,
                json.loads(json.dumps(x.record())),
            )
            assert j == x.winner


def test_clustered_comparison():
    from research.glyph_concordance import grade, recount
    import numpy as np

    rng = np.random.default_rng(2001)
    rows = []
    groups = {s: [] for s in ["en", "zh", "book", "pooled"]}
    for language in ["en", "zh", "book"]:
        for i in range(18):
            d = {k: bool(rng.integers(2)) for k in grade.COLUMNS}
            groups[language].append(d)
            groups["pooled"].append(d)
            rows.append(
                dict(
                    d,
                    pair=i // 2,
                    slot=i % 2,
                    library=language,
                    same=True,
                    same_marks=False,
                    same_trace=False,
                    certified=False,
                    winners={},
                )
            )
    result = grade.summarize(rows)
    assert recount.stats(result, groups) == 32


def test_fixed_copy_prompt_and_budget():
    from types import SimpleNamespace
    from research.glyph_concordance.copy_pages import chunks

    groups = list(chunks([dict(kind="page", n=n) for n in range(730, 762)]))
    assert sum(map(len, groups[0][1])) == 32
    assert (
        max(max(item["n"] for item in group) * len(group) for group in groups[0][1])
        <= 4096
    )

    class Tokenizer:
        def apply_chat_template(self, items, **kwargs):
            assert items[0]["content"][1]["text"] == g.COPY
            return "IMAGE"

        def encode(self, text, **kwargs):
            return [151655] if text == "IMAGE" else [124]

    q = g.query(Tokenizer(), SimpleNamespace(length=13))
    assert len(q.ids) == 13
