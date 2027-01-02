"""Check interventions on constructed layout only, with no fitted scores or labels."""

from itertools import product

from equisymbol.reading_tables import stream
from research.reading_tables import labels


def test_strict_bound():
    for gap, drift in product([0.0, 1.5, 2.0, 2.25, 10.5], [0.0, 1.0]):
        out = labels.proof(
            {0: gap, 1: 0.0}, {0: drift, 1: gap - drift}, lambda x: 1 - x
        )
        assert out == {
            "gap": gap,
            "drift": drift,
            "certified": gap > 2 * drift,
            "tie": not gap,
        }


def test_reverse_twice():
    for index in [None, *product(range(8), range(6))]:
        change = labels.moved(index, 8, 6)
        assert labels.moved(change, 8, 6) == index
        if index and index[0] == 0:
            assert change[0] == 0


def test_hidden_labels():
    body = "1\tPark\t15 Road\t0900-1230\t0001\t0002"
    title = "Ref\tSite\tAddress\tTime\tOffice\tDirect"
    before = stream.obtain(None, title + "\n" + body)
    swap, hidden = labels.interventions(before)
    restore, other = labels.interventions(swap)
    assert swap.doc.text.endswith("Direct\tOffice\n" + body)
    assert restore.doc.eqr == before.doc.eqr
    assert hidden.doc.text.endswith("·\t·\n" + body)
    assert hidden.doc.eqr == other.doc.eqr
