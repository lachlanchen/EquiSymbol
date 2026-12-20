from copy import deepcopy
import numpy as np
import pytest
from research.reading_intention import score as v


def paired(omit=False):
    for i in range(64):
        for language in v.LANG:
            for reverse in range(2):
                responses = {}
                for name in v.z.ARMS:
                    right = (name in ("photo", "meaning") or i % 2 == 1) or not reverse
                    views = dict.fromkeys(
                        v.VIEWS,
                        dict(
                            good=right,
                            raw=right,
                            unordered=True,
                            marked=True,
                            empty=False,
                        ),
                    )
                    responses[name] = dict(
                        scores=dict.fromkeys(v.TASKS, views),
                        opened="opened",
                        title=True,
                        chosen=True,
                        direction=right,
                    )
                if not (omit and reverse and i == 3):
                    yield dict(
                        rank=str(i),
                        lang=language,
                        reverse=bool(reverse),
                        answers=responses,
                        tag=i % 16,
                    )


def test_block_and_retention_rule():
    x = v.results(list(paired()), fresh=True)
    assert x["readers"]["local"]["operations"]["auto"]["clear"]["total"] == 64
    assert x["deltas"]["auto"]["meaning-convolution"]["delta"] == 0.5
    assert x["deltas"]["auto"]["meaning-photo"]["ci"] == [0.0, 0.0]
    negative = {g: dict(n=100, diverted=dict(meaning=5, photo=5)) for g in v.NEGATIVE}
    q = v.decide(x, negative)
    assert q["auto"]["candidate"] == q["explicit"]["candidate"] == "photo"
    negative["facts"]["diverted"]["photo"] = 6
    assert v.decide(x, negative)["auto"]["candidate"] == "meaning"
    negative["general"]["diverted"]["meaning"] = 6
    assert v.decide(x, negative)["auto"]["candidate"] is None
    limited = deepcopy(x)
    for k in v.p.ROUTES:
        limited["readers"][k]["operations"]["explicit"]["shorter"]["pairs"]["zh"] = 32
    assert v.decide(limited, negative)["explicit"]["candidate"] is None


def test_repeated_or_absent_reverse():
    with pytest.raises(ValueError):
        v.paired(list(paired(True)), "photo", "auto", "clear")
    full = list(paired())
    with pytest.raises(ValueError):
        v.paired(full + [full[-1]], "photo", "auto", "clear")
    assert v.paired(full, "convolution", "auto", "clear").mean() == 0.5


def test_need_every_original_and_stop():
    body = ["a", "b", "c"]
    p = dict(marks=body, stop="stop", payload="ok")
    doc = dict(views=dict(clear=dict(replies=[p, dict(p, marks=body[::-1])])))
    row = dict(reverse=False)
    assert v.one(row, doc, "clear", True, body, True)["good"]
    assert not v.one(row, doc, "clear", False, body, True)["good"]
    assert not v.one(row, doc, "clear", True, body, False)["good"]
    result = v.one(row, doc, "clear", True, body[::-1], True)
    assert not result["good"] and result["unordered"]
    assert not v.one(row, doc, "move", True, [], True)["empty"]
    p["stop"] = "cap"
    assert not v.one(row, doc, "clear", True, body, True)["good"]


def test_constants_do_not_erase_language_failure():
    idx = np.tile(np.arange(16), (5, 1))
    x = np.tile([1, 0], (16, 1))
    y = np.zeros_like(x)
    assert v.compare(x, y, idx) == dict(gains=16, losses=0, delta=0.5, ci=[0.5, 0.5])
