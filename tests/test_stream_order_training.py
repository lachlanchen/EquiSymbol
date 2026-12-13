"""Small synthetic pages check the intervention, including a one-marker input."""

from types import SimpleNamespace as Attr

import numpy as np
import pytest

from radial.stream_codec import V, END
from research.stream_order_pairs import patterns
from research.stream_order_training import rearrange, base
from research.stream_order_questions import prompts, clean


def page():
    return Attr(
        head="山",
        pictures=tuple(dict(c="山", stage=k) for k in ("oracle", "seal", "clerical")),
        sections=[
            dict(
                source="unihan",
                title="sign",
                head="山",
                abridged=[],
                facts={"Mandarin": "shān", "definition": "mountain"},
            ),
            dict(
                source="glyph-origin",
                title="pictogram",
                head="山",
                abridged=[],
                facts={"glyph origin": "A landscape."},
            ),
        ],
        text=lambda: "a test article",
    )


def test_contrasts():
    p = page()
    total = {k: 0 for k in ("single", "order", "plain", "fact")}
    for task, group in patterns(p):
        total[task] += 1
        assert all(x.images == group[0].images for x in group)
        if len(group) == 2:
            a, b = group
            assert a.question != b.question
            if task == "order":
                assert a.indices[::-1] == b.indices and a.refs == b.refs
            else:
                assert a.indices == b.indices and a.refs[1] != b.refs[1]
    assert total == dict(single=2, order=8, plain=6, fact=12)


def test_block_permutation():
    p = page()
    a = next(iter(patterns(p)))[1][0]

    def encode(x):
        return tuple(x.encode("utf8"))

    t, r, s = a.bind(encode, p)
    values = np.array(t.prompt + t.target + r.prompt + r.target, dtype="<u2")
    rows = np.array(
        [
            (0, len(t.prompt), len(t.target), 0, 0, 0, 0),
            (t.length + 1, len(r.prompt), len(r.target), 0, 3, 3, 3),
        ],
        dtype=base.previous.DT,
    )
    early = rearrange(values, rows, np.array([s], "<u2"))
    k = t.length + 1 + len(r.prompt)
    assert early.tolist()[:k] == values.tolist()[:k]
    title, pics, quote = a.blocks(encode)
    assert tuple(early[k:].tolist()) == title + quote + pics + (END,)
    assert early[k:].max() == V + 2
    assert sorted(early.tolist()) == sorted(values.tolist()) and not np.array_equal(early, values)
    with pytest.raises(ValueError):
        rearrange(values, rows, np.array([s], "<u2") + 1)


def test_unavailable_source_and_single_image():
    p = page()
    p.pictures = p.pictures[:1]
    p.sections[0]["facts"].pop("definition")
    examples = list(patterns(p))
    assert {a for a, _ in examples} == {"plain", "single"}
    p.sections[0]["facts"].pop("Mandarin")
    assert not list(patterns(p))


def test_fresh_questions():
    blocked = set()
    for _ in range(2):
        for z in (0, 1):
            items = prompts("山", 0, z, blocked)
            assert all("山" in q and clean(q) in blocked for q in items)
    assert len(blocked) == 12
