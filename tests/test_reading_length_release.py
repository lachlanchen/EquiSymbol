"""Reopen the actual opaque pixels from both duration policies."""

import numpy as np
import pytest
import torch

from research.reading_on import origin, write, grade as g, recount as a
from research.reading_length import release as r, study as z, grade, write as new
from equisymbol.ink_span import answer
from equisymbol.reading_on import canvas as cv
from equisymbol.reading_length.model import Length


def test_full_batch_without_words(monkeypatch):
    torch.manual_seed(337)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    table = np.frombuffer(
        b"".join(sorted(cv.units(origin.paint("大山水")))), np.uint8
    ).reshape(3, 128)
    eye = torch.nn.ModuleDict(dict(eye=answer.eye.Eye(3)))
    reader = answer.context.Reader(3, 2)
    reader.directions.normal_(std=0.02)
    reader.marker.normal_(std=0.02)
    room = cv.Room.make(
        answer.Model(eye, reader).eval().requires_grad_(False),
        table,
        np.arange(1, 4),
        torch.empty(0, 768),
    )

    net = Length(4).eval()
    monitor = new.Observe(net)
    # Force long commitments over a field with novel shapes and a duplicated page.
    with torch.no_grad():
        net.gates.bias[0] = 10.0
        net.duration.bias.fill_(-40.0)
        net.duration.bias[3] = 20.0
    batch = [
        (dict(mode=mode), origin.paint(p), origin.paint(q))
        for mode, p, q in [
            ("normal", "火山。大水", "丙山"),
            ("other_q", "火山。大水", "水多"),
            ("normal", "白日依山盡", "大水"),
        ]
    ]
    with torch.inference_mode():
        results = write.predict(
            room,
            dict(length=monitor, single=net),
            batch,
            write.Counter(),
            compare=False,
            kwargs=dict(single=dict(short=True)),
        )
    claims = []
    for row, (key, p, q), adv in zip(results, batch, monitor.cert, strict=True):
        full = row["arms"]["length"]
        n = full["length"]
        full["horizon"] = [min(v, n - i) for i, v in enumerate(adv[:n])]
        claims.extend(full["horizon"])
        paths = list(r.restore(row, key, p, q, table, room.lookup))
        assert len(paths) == 2
        assert all(item[1]["length"] * 128 == len(item[2]) for item in paths)
        if n:
            full["horizon"][0] = 1
            with pytest.raises(AssertionError):
                list(r.restore(row, key, p, q, table, room.lookup))
    assert max(claims) == 3


def test_survival_margins_and_recount():
    sets = []
    for i in range(15):
        arms = {}
        for arm in (
            "length",
            "follow",
            "jump",
            "lead",
            "single",
            "single/other_p",
            "single/other_q",
            "length/other_p",
            "length/other_q",
        ):
            hit = int(arm == "length" and i > 2 or arm == "single" and i > 7)
            arms[arm] = dict(
                ink="a" if hit else "b",
                exact=hit,
                any=hit,
                edit=float(hit),
                best_edit=float(hit),
            )
        sets.append(
            dict(
                panel="historic", arms=arms, i=i, group="b", category="new", clean=True
            )
        )
    panels = g.aggregate(
        sets + [v | dict(panel="additional") for v in sets], grade.PAIRS, z.SEED, z.FITS
    )
    assert grade.decision(panels)["advantage"]
    assert a.resample(sets, panels["historic"], z.SEED, 24)[0] == 24
    panels["additional"]["paired"]["length_single"]["exact"]["interval"][0] = 0
    assert not grade.decision(panels)["advantage"]
    assert grade.decision(panels)["useful"]
