"""Source-only invariants for science alternatives. No answers loaded."""

from pathlib import Path

import pytest
from research.diagram_coupling import deck as d


def keys():
    return {
        k: set()
        for k in (
            "raw",
            "normalized",
            "images",
            "older_images",
            "stems",
            "menu",
            "unordered",
            "alternatives",
        )
    }


def test_guard_uses_only_source_fields():
    sheet = Path("equisymbol/sight_ui/examples/calendar-page-0.png").read_bytes()
    item = dict(
        image=dict(bytes=sheet),
        question="What day?",
        options=["Tue", "Wed", "Thu", "Tue"],
    )
    with_files = {}
    current = keys()
    r = d.assemble(item, 0, current, with_files.__setitem__)
    assert r["clean"] and r["strict"] and r["duplicate_pixels"] and r["duplicates"]
    assert len(with_files) == 8 and len(r["panels"]) == 7
    assert with_files["0/0.eqg"] == with_files["0/3.eqg"]
    current["unordered"].add(tuple(sorted(d.signature(item["options"][::-1]))))
    current["images"].add(r["rgb"])
    r2 = d.assemble(item, 0, current, with_files.__setitem__)
    assert not r2["clean"] and r2["overlap"]["unordered"] and r2["overlap"]["picture"]
    assert r2["packets"] == r["packets"] and r2["panels"] == r["panels"]


def test_donor_preserves_full_order_and_uses_next_distinct_rgb():
    assert list(d.donors(["x", "x", "y", "x"])) == [2, 2, 3, 2]
    with pytest.raises(ValueError):
        list(d.donors(["x", "x"]))
