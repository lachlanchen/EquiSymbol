from copy import deepcopy
from types import SimpleNamespace

import pytest
from radial.stream_codec import START, END
from radial.stream_actions import Alphabet, Spellings
from radial.stream_factor_code import VisualChannel
from radial.stream_raster import Tiles
from research.stream_exam_kit import native_codec
from research.check_stream_portable import rank, respond, VARIANTS
from research.choose_stream_portable import grouped, decide, verify
from research.stream_portable_cases import TASKS


class Replay:
    def __init__(self, codec):
        self.codec = codec

    def generate(self, ids, available, *, requests, wire, limit):
        assert available[0] is False and all(available[1:])
        assert not requests and not wire
        return SimpleNamespace(
            ids=(*self.codec.encode("字🖋"), END), stop="eos", text="字🖋", valid_utf8=True
        )


def test_control_and_byte_fidelity():
    codec = native_codec()
    channel = VisualChannel(Alphabet.native(Spellings(Tiles.load()), codec))
    item = dict(
        id="opaque", group="a", task="numbers", ids=[START, *codec.encode("once")], limit=24, lost=0
    )
    item["prompt"] = rank(item["ids"])
    t = respond(SimpleNamespace(channel=channel, model=SimpleNamespace(_session=Replay(codec))), item)
    verify(item, t, channel, codec)
    for field, value in [
        ("text", "字"),
        ("hex", "abcd"),
        ("glyphs", None),
        ("ids", []),
        ("stop", "control"),
    ]:
        with pytest.raises(ValueError):
            verify(item, dict(t, **{field: value}), channel, codec)


def test_cluster_scores():
    cases = []
    rows = []
    for t in TASKS:
        for i in range(4):
            for v in ("intact", "exchanged"):
                cases.append(dict(task=t, source=v, group=i))
                rows.append(
                    {
                        a: dict(
                            eos=1,
                            valid=1,
                            value=float(i == 0 or a == "slim"),
                            exact=0,
                            malformed=0,
                            contains=0,
                            same=0,
                            cap=0,
                            control=0,
                        )
                        for a in VARIANTS
                    }
                )
    tasks, averages = grouped(cases, rows)
    assert averages["slim"]["loss"] == -0.75
    assert averages["full"]["equal_task"] == 0.25
    assert tasks["mlqa"]["slim"]["families"] == 4
    assert tasks["mgsm"]["int8"]["ci"] == [0.0, 0.0]


def test_precedence_and_rejection():
    trials = {
        n: dict(
            cost=dict(
                language_weights=14 if n.endswith("8") else 42,
                logical=11 if n.startswith("slim") else 14,
            ),
            language=dict(total=dict(nll=3.0, agreement=0.97), sources={"a": dict(total=dict(nll=3.0))}),
            clock=dict(cached_per_s=15 if n.endswith("8") else 10),
        )
        for n in VARIANTS
    }
    answers = {n: dict(eos=127, malformed=0, loss=0.0, worst=0.0) for n in VARIANTS}
    assert decide(trials, answers)["selected"] == "slim8"
    cut = deepcopy(trials)
    cut["slim8"]["clock"]["cached_per_s"] = 11.0
    assert decide(cut, answers)["selected"] == "slim"
    answers["slim"]["malformed"] = 1
    assert decide(cut, answers)["selected"] == "int8"
    answers["int8"]["worst"] = 0.11
    assert decide(cut, answers)["selected"] == "full"
