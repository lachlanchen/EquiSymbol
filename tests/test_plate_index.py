"""No human-authored page labels enter a directory."""

import gzip
from io import BytesIO
from types import SimpleNamespace
from pathlib import Path
import fitz
import numpy as np
import pytest

from equisymbol.document_eye import plate_index as p


def fixture_page(path):
    with fitz.open() as pdf:
        for _ in range(2):
            pdf.new_page(width=110, height=84)
        pdf.save(path)


def test_blank_page(tmp_path):
    file = tmp_path / "source.pdf"
    fixture_page(file)
    blank = SimpleNamespace(status="no_plate", turns=0, items=())
    camera = SimpleNamespace(read=lambda _: blank)
    with p.opened(file) as doc:
        assert p.picture(doc, 1).size == (1100, 840)
        with pytest.raises(ValueError):
            p.picture(doc, 0)
        rows = [r for r, d in p.visit(doc, "scan", camera, None)]
        with pytest.raises(ValueError):
            list(p.visit(doc, "../scan", camera, None))
    assert [r["page"] for r in rows] == [1, 2]
    index = p.Catalog(p.loads(gzip.decompress(p.compress(rows))), ["人", "大"])
    assert index.rank({"weights": {"大": 1}}, "scan")["status"] == "no_column"
    with pytest.raises(ValueError):
        index.rank({"weights": {}}, "other")
    with pytest.raises(ValueError):
        p.Catalog(rows + rows, ["人", "大"])


def test_retained_columns():
    rows = []
    symbols = list("石木水土日")
    for edition, num in (("A", 2), ("B", 3)):
        for i in range(num):
            q = p.m.reduced(
                symbols, np.roll([0.89, 0.06, 0.02, 0.02, 0.01], i), limit=2
            )
            r = p.m.reduced(
                symbols, np.roll([0.57, 0.28, 0.05, 0.05, 0.05], i + 1), limit=2
            )
            rows.append(
                dict(
                    edition=edition,
                    page=i + 1,
                    record=dict(status="ready", items=[{}]),
                    all=q,
                    last=r,
                )
            )
    catalog = p.Catalog(rows, symbols)
    given = dict(weights={"木": 0.89})
    assert catalog.rank(given)["status"] == "ambiguous"
    assert catalog.rank(given, "A")["answer"]["page"] == 2
    assert catalog.rank(given, "B", "last")["answer"]["page"] == 1
    with pytest.raises(ValueError):
        catalog.rank(given, "B", "none")
    rows[0]["all"]["probability"]["黑"] = 0.04
    with pytest.raises(ValueError):
        p.Catalog(rows, symbols)


def test_alphabet(tmp_path):
    before = p.print_alphabet("水山人")
    data = BytesIO()
    p.save_alphabet(data, before)
    path = Path(tmp_path) / "table.npz"
    path.write_bytes(data.getvalue())
    after = p.names.Alphabet.load(path)
    assert set(after.names) == set("水山人")
    assert np.array_equal(before.keys, after.keys)
