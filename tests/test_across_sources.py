"""Only in-memory fixtures. No HotpotQA labels are read."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from research.reading_across_pages import data as d


def test_presentation_order_and_label_isolation(tmp_path):
    row = dict(
        id="tag",
        question="one?",
        answer="never",
        context=dict(title=["Q", "R"], sentences=[["A", " B."], ["C", "D "]]),
        supporting_facts=dict(title=["R", "Q", "R"], sent_id=[0, 0, 1]),
    )
    table = pa.Table.from_pylist([row])
    fit = tmp_path / "train-1.parquet"
    evaluation = tmp_path / "validation-1.parquet"
    pq.write_table(table, fit)
    # With no target columns at all, evaluation should still work.
    pq.write_table(table.drop_columns(["answer", "supporting_facts"]), evaluation)
    a = next(d.sources([fit], True))
    assert a[2] == [("Q", "A B."), ("R", "CD ")] and a[3] == ("R", "Q")
    assert next(d.sources([evaluation])) == (*a[:3], None)
    with pytest.raises(ValueError):
        next(d.sources([evaluation], True))
    with pytest.raises(ValueError):
        next(d.sources([fit]))


def test_pair_labels():
    assert d.support(["A", "B", "C"], ["C", "A"]) == [0, 2]
    for bad in [("A", "A"), ("A", "D"), ("A", "B", "C"), ("A",), ()]:
        assert d.support(["A", "B", "C"], bad) is None
    assert d.support(["A", "A", "B"], ["A", "B"]) is None
    assert d.fingerprint("A", [("B", "CC")]) != d.fingerprint("AB", [("C", "C")])
    ids = ["x" + str(i) for i in range(1000)]
    assert {ids[i] for i in d.selection(ids)} == {ids[::-1][i] for i in d.selection(ids[::-1])}
    assert len(d.selection(ids)) == d.COUNT
    with pytest.raises(ValueError):
        d.selection(["a", "a"])


def test_unknowns_have_physical_addresses(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    lib = d.Library()
    fields = lib.encode("一!!", [("一", "!!"), ("??", "? "), ("一", "")])
    assert fields[1][0][0] == fields[1][2][0]
    p = d.Pictures({"pictures": lib.write()})
    q, books = p.fields(dict(fields=fields))
    assert np.array_equal(q, np.concatenate(books[0]))
    assert len(books[2][1]) == 0 and np.all(q > 0)
    assert p.space in p.white and np.all(p.pixels[p.space - 1] == 255)
    assert books[1][1][-1] == p.space
    assert all(x.dtype == np.uint16 for pair in books for x in pair)
    with pytest.raises(IndexError):
        p[-1]
