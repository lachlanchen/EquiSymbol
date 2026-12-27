from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
from research.reading_on import release as r, origin, write
from research.reading_on.study import c
from equisymbol.ink_span import answer as a
from equisymbol.reading_on import canvas as cv, model as m
import torch


def test_reopen_answer_and_refuse_cross_field_trace():
    bank = origin.bitmap("京")
    unknown = origin.bitmap("甲")
    X = [None, unknown, None, unknown, bank, None]
    record = dict(
        stop="eos",
        length=2,
        trace=[
            [-1, 1, 3, 0.6, 0.45, 0, 1, 0.1],
            [1, 2, 4, 0.9, 0.74, 0.05, 1, 0.82],
            [0, 0, -1, 0.4, 0.4, 0.4, 1, 0.4],
        ],
    )
    raw = r.verify_trace("follow", record, X, [bank], {bank})
    assert raw == unknown + bank
    for words in [raw, b"", bank + unknown + bank]:
        eqg, png, boxes = r.emit(words)
        mem = BytesIO()
        meta = {"boxes": boxes}
        with ZipFile(mem, "w") as z:
            for label, value in (("eqg", eqg), ("png", png)):
                meta[label] = c.digest(value)
                z.writestr(meta[label] + "." + label, value)
        with ZipFile(mem) as z:
            assert r.archive(z, meta) == words
    record["trace"][0][0] = -3
    with pytest.raises(AssertionError):
        r.verify_trace("follow", record, X, [bank], {bank})
    record["trace"][0][0] = -1
    X[3] = None
    record["trace"][0][2] = 1
    with pytest.raises(AssertionError):
        r.verify_trace("follow", record, X, [bank], {bank})


def test_full_batch_without_words(monkeypatch):
    torch.manual_seed(337)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    table = np.frombuffer(
        b"".join(sorted(cv.units(origin.paint("大山水")))), np.uint8
    ).reshape(3, 128)
    eye = torch.nn.ModuleDict(dict(eye=a.eye.Eye(3)))
    reader = a.context.Reader(3, 2)
    reader.directions.normal_(std=0.02)
    reader.marker.normal_(std=0.02)
    room = cv.Room.make(
        a.Model(eye, reader).eval().requires_grad_(False),
        table,
        np.arange(1, 4),
        torch.empty(0, 768),
    )
    nets = {arm: m.Writer(4, arm).eval() for arm in write.o.FITS}
    samples = [
        (dict(mode=mode), origin.paint(p), origin.paint(q))
        for mode, p, q in [
            ("normal", "火山。大水", "丙山"),
            ("other_q", "火山。大水", "水多"),
        ]
    ]
    store = write.Counter()
    with torch.inference_mode():
        results = write.predict(room, nets, samples, store)
    verified = 0
    for row, (key, p, q) in zip(results, samples, strict=True):
        for name, rec, raw in r.restore(row, key, p, q, table, room.lookup):
            assert rec["length"] * 128 == len(raw)
            if name == "lead":
                assert raw == origin.paint("火山。")
            verified += 1
    assert verified == 8
