from itertools import product
from types import SimpleNamespace

import pytest

from research.printed_questions import prepare as p, emit, grade as g


def example():
    return dict(key="en-news", id="sample", passage="zooz oo x", questions=["What?", "Which?"])


def test_separate_views():
    page = example()
    ims = [p.turn(page, 0, v)[0]["content"] for v in p.VIEWS]
    assert ims[0][0] == dict(type="image")
    assert ims[0][1:] == ims[2] and len(ims[1]) == 1
    assert ims[1][0]["text"] == ims[2][0]["text"] + "\n\n" + page["passage"]
    assert page["passage"] not in str(ims[0]) and page["questions"][1] not in str(ims)


def test_ambiguity_stopping_and_no_spelling_repair():
    assert g.matches("aaaa", "aa") == 3

    def assess(answer, stop="eos"):
        return g.check_span(dict(text=answer, stop=stop), example()["passage"], [[3, 7]])

    assert assess("zoo")["exact"] and not assess("zoo")["strict"]
    assert assess("z oo")["coincident"] and not assess("z oo")["unique"]
    assert not assess("z oo", "limit")["exact"]
    assert not assess("z oo.")["exact"] and assess("ZOO")["unsupported"]
    assert assess("\n")["empty"]
    fake = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda x, **kwargs: str(x)))
    assert emit.decode(fake, [2, 1], [1])["text"] == "[2]"
    assert emit.decode(fake, [2] * 96, [1])["stop"] == "limit"
    with pytest.raises(ValueError):
        emit.decode(fake, [1, 2, 1], [1])


def fixture(timed):
    page = example()
    row = {k: page[k] for k in ("id", "key")}
    native = {}
    for a in g.SYSTEMS:
        if a not in p.VIEWS and a != "unique":
            native[a] = [
                dict(slot=0, sites=[0, 1, 2], exact=False, strict=False, failed=None),
                dict(slot=1, sites=[8], exact=True, strict=True, failed=None),
            ]
    answers = [
        dict(
            **row,
            slot=slot,
            view=view,
            clock=timed and view == "image",
            stop="eos",
            text="?" if view == "question" else ["zoo", "x"][slot],
        )
        for slot, view in product(range(2), p.VIEWS)
    ]
    return g.join(page, dict(**row, targets=[[[3, 7]], [[8, 9]]]), dict(**row, image=native), answers)


def test_two_questions_share_draws_and_all_conditions_share_pixels():
    pair = [fixture(False), fixture(True)]
    data = [dict(pair[int(i < 8)], key=k) for k in g.sources.COLLECTIONS for i in range(64)]
    m = g.average(data, 64)
    assert not m["quality"] and m["comparator"] and not any(m["limits"].values())
    assert m["effects"]["aligned-image"]["interval"] == [-0.5, -0.5]
    assert m["effects"]["aligned-unique"]["interval"] == [0.0, 0.0]
    assert m["collections"]["en-news"]["scores"]["image"]["timed_correct"] == 16
    assert m["average"]["unique"] == m["average"]["aligned"] == 0.5


def test_timing_keeps_and_checks_each_repeated_answer():
    rows = [dict(clock=i % 2 == 0, stop="eos") for i in range(128)]
    clocks = [
        dict(index=i * 2, sweep=j, ns=23_000_000, verified=j != 2) for j in range(3) for i in range(64)
    ]
    x = emit.latency(clocks, rows)
    assert x["verified"] == 128 and x["median_ms"] == 23
    clocks[3]["index"] += 1
    with pytest.raises(AssertionError):
        emit.latency(clocks, rows)
