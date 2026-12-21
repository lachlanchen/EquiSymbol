"""Directional answering, whole-family contrasts and the published decision rule."""

from io import BytesIO
from zipfile import ZipFile
import pytest
import numpy as np
from research.pictured_catalogue import assess as a, recount as b
from research.pictured_catalogue.study import PRESENTATIONS
from research.pictured_catalogue.emit import c
from equisymbol.visible_reply import Carrier
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from PIL import Image


def test_direction_and_stop():
    colours = ["red", "green", "blue"]
    cells = tuple(Glyph.from_image(Image.new("RGB", (12, 12), k)) for k in colours)
    target = [v.digest for v in cells]
    gold = dict(
        id="x",
        family=2,
        title="木",
        language="en",
        reverse=True,
        rows=target,
        captioned="sheet",
        form=0,
        ordinal=0,
        cohort="transfer",
    )
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        orders = []
        for seq in (cells, cells[::-1]):
            raw = Carrier.make(lexicon(), Folio(seq)).payload
            key = c.digest(raw)
            z.writestr(key + ".eqg", raw)
            orders.append(
                dict(
                    payload=key,
                    marks=[x.digest for x in seq],
                    rows=[1 + cells.index(v) for v in seq],
                    stop="stop",
                    sheet="sheet",
                )
            )
    no = dict(name=None)
    pooled = dict(
        name="木",
        decision=dict(
            name="木", certified=True, stable=True, coarse=False, visited=[(), (8,)]
        ),
    )
    direction = dict(
        single=False,
        reverse=True,
        mean=-0.5,
        trials=[
            dict(logits=x, difference=d)
            for x, d in zip(
                ([1.0, 0.0], [0.0, 1.0], [0.0, 2.0], [2.0, 0.0]),
                (1.0, 1.0, -2.0, -2.0),
                strict=True,
            )
        ],
    )
    r = dict(direction=direction, titles=dict(greedy=no, pooled=pooled), arms={})
    for key, (mode, crossed) in b.CONDITIONS.items():
        z = (
            dict(clear=orders[int(crossed)], blind=orders[0])
            if mode == "pooled"
            else {}
        )
        r["arms"][key] = dict(
            selector=mode,
            reverse=crossed,
            status="opened" if z else "no_title",
            outputs=z,
        )
    graded = a.grade(gold, r, target, None)
    success = [k for k, v in graded["metrics"].items() if v["exact"]]
    assert success == ["both_clear"]
    with ZipFile(buf) as archive:
        assert b.evaluate(gold, r, None, archive, graded, target) == graded["metrics"]
        orders[1]["stop"] = "cap"
        assert not a.grade(gold, r, target, None)["metrics"]["both_clear"]["exact"]
        with pytest.raises(AssertionError):
            b.evaluate(gold, r, None, archive, graded, target)


@pytest.mark.parametrize("size", [65, 128])
def test_dependent_answers(size):
    rng = np.random.default_rng(4)
    results = {}
    for cohort in ("previous", "transfer"):
        codes = list(a.CODES) + (["earlier"] if cohort == "previous" else [])
        answers = []
        records = []
        for i in range(size):
            for lang, rev in PRESENTATIONS:
                flags = {
                    k: {
                        u: (
                            k in ("both_clear", "pooled_clear") or bool(rng.integers(2))
                        )
                        for u in a.LEVELS
                    }
                    for k in codes
                }
                sample = dict(
                    ordinal=i,
                    language=lang,
                    reverse=rev,
                    form=i % 16,
                    metrics=flags,
                    coded=dict(covered=True),
                    cohort=cohort,
                )
                answers.append(sample)
                records.append((i, lang, rev, i % 16, flags, sample["coded"]))
        post = a.report(answers)
        outcome, four, _ = b.verify(records, post)
        assert outcome["crossed_clear"] and not outcome["pooled_clear"] and four == size
        results[cohort] = post
    d = a.selection(results)
    assert d["recommend"] and d["pooling_advantage"] and not d["direction_advantage"]
    results["transfer"]["methods"]["both_clear"]["exact"]["all"] = size // 2
    assert not a.selection(results)["recommend"]
