import pytest
from types import SimpleNamespace

from radial.stream_compact_reference import CompactIllustrator
from radial.stream_illustrated_writer import Illustrator
from research.grade_stream_compact_reference import paired


def test_protect_families_not_rows():
    rows = []
    for i in range(128):
        for j in range(2 + (i >= 64)):
            scores = {
                k: dict.fromkeys(("main", "grounded", "title", "pictures", "construction"), v)
                for k, v in [("packed", i < 64), ("float", i >= 64)]
            }
            rows.append(dict(group=i, scores=scores))
    report = paired(rows)
    assert report["main"]["float"] == report["main"]["packed"] == 0.5
    assert report["main"]["difference"] == 0
    assert report["main"]["interval"][0] < 0 < report["main"]["interval"][1]
    with pytest.raises(ValueError):
        paired(rows[1:])


def test_gate_and_writer_identity():
    assert CompactIllustrator.write is Illustrator.write
    assert CompactIllustrator.consult is Illustrator.consult
    with pytest.raises(ValueError, match="int8"):
        CompactIllustrator.attach(
            SimpleNamespace(
                guard=__import__("threading").Lock(),
                basis="direct",
                model=SimpleNamespace(language=None),
            ),
            {},
            "x",
        )
