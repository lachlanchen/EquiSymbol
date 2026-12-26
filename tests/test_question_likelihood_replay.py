from collections import Counter
from itertools import product

import pytest

from equisymbol.visual_dialogue.question_likelihood import Language, Volume
from research.question_likelihood import rank, recount


A, B, C, D = [bytes([i]) * 32 for i in range(4)]


@pytest.mark.parametrize("mode", rank.MODES)
def test_replay(mode):
    fit = [(A, A, A, B, A, A, A), (B, A, B), (A, A, B)]
    p = Language.fit(fit)
    pages = [(), (A, A, A, A, A, B, C), (B, A, C, C), (B, A, C, C)]
    v = Volume(p, pages)
    image = [-4, -8, 1, 1]
    table = Counter()
    totals = Counter()
    for row in fit:
        for i in range(len(row)):
            for k in range(max(0, i - 4), i + 1):
                table[row[k : i + 1]] += 1
                totals[row[k:i]] += 1
    occ = {}
    for i, row in enumerate(pages):
        for left in range(len(row)):
            for right in range(left + 1, len(row) + 1):
                d = occ.setdefault(row[left:right], {})
                f, n = d.get(i, (left, 0))
                d[i] = (f, n + 1)
    samples = [(C,) * 70, (A,) * 32, (D,), (), *product((A, B, C, D), repeat=3)]
    for q in samples:
        out = v.predict(q, image, **rank.OPTIONS[mode])
        i, e, ch, gap, err = recount.evidence(
            q, pages, occ, image, mode, out.record(), 4, table, totals
        )
        assert e < 2e-11 and gap == 0 and i == out.winner and err < 2e-11
    item = v.predict((A, A, A), image, **rank.OPTIONS[mode]).record()
    item["scores"] = [9.0] * 4
    with pytest.raises(AssertionError):
        recount.evidence((A, A, A), pages, occ, image, mode, item, 4, table, totals)
