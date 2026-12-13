"""No weights, evaluation text, downloads or training bank are needed."""

from random import Random
from research.stream_transfer_books import fill, Position
from research.stream_phrase_requests import versus
from research.stream_teacher_frames import prompts, screen, frames, CLOSE


def test_complete_plan():
    p = list(prompts())
    assert len(p) == len({s for _, s in p}) == len({tuple(k) for k, _ in p}) == 768
    for (z, g, _, _), s in p:
        assert s.count("<|im_start|>") == 3 and s.count("<|im_end|>") == 2
        assert s.count("ZUNPI") > 1 and ("RELVI" in s) == (g >= 4)


def test_single_target():
    assert fill("Can you define “ZUNPI”?", 0, 2, "w", "", 1) == "Can you define w?"
    assert fill("字典中 “ ZUNPI ” 怎么写？", 1, 2, "龢", "", 1) == "字典中龢怎么写？"
    assert fill("ZUNPI", 0, 2, "ZUNPI", "", 0) == "ZUNPI"
    assert screen(0, 2, "Tell me what ZUNPI means?", False) == "cap"
    assert screen(0, 2, "Tell me what ZUNPI means?", True) == "accepted"
    assert screen(0, 2, "Tell me what ZUNPI means?\n1. hi", True) == "format"
    assert screen(0, 2, "Tell me what ZUNPI and Zunpi mean.", True) == "holes"
    assert screen(0, 2, "Is this exampleZUNPI real?", True) == "joined"
    assert screen(1, 2, "Tell me what ZUNPI means?", True) == "language"
    s = dict(index=[1, 1, 1, 1, 1], text="查一下ZUNPI的词义", stop=CLOSE)
    f, count, names = frames([s, s])
    assert len(f) == 1 and count == {"accepted": 1, "duplicate": 1} and names == {"1-origin": 1}


def test_two_titles_and_embedded_subjects():
    assert screen(1, 4, "ZUNPI和RELVI，解释前一个？", True) == "accepted"
    assert screen(1, 5, "ZUNPI和RELVI，解释前一个？", True) == "reference"
    assert screen(1, 5, "RELVI和ZUNPI，解释后一个？", True) == "reference"
    assert screen(0, 4, "ZUNPI, RELVI. Define the first word.", True) == "accepted"
    assert (
        fill("ZUNPI vs RELVI, explain the second.", 0, 5, "start", "star", 0)
        == "star vs start, explain the second."
    )
    assert fill("ZUNPI + RELVI", 1, 4, "RELVI", "ZUNPI", 0) == "RELVI + ZUNPI"
    for z in (0, 1):
        for k in (0, 1):
            r = Random(2905)
            for _ in range(256):
                ask = Position(r, k)
                y = versus("YXQ", "TWZ", z, ask)
                assert ask.pos is None
                assert (y.index("YXQ") < y.index("TWZ")) == (k == 0)
