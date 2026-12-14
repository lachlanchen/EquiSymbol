from base64 import b64encode

import pytest
import torch
from radial.stream_glance import Selector
from radial.stream_interval_votes import Votes
from radial.stream_shaping import Shaper
from research import time_stream_votes as m


def test_latency_and_agreement_denominators():
    log = []
    for j in range(8):
        for a in m.sequence(j):
            duration = (1000 if j == 0 else 31 if a == "pages" else 3) * 10**6
            for i in range(64):
                ns = dict(total=duration) if j < 7 else dict(measure=17, score=99)
                log.append(
                    dict(arm=a, ns=ns, round=j, index=i, ink=True, address=True, equal=bool(i + j))
                )
    out = m.summarize(log)
    assert out["vote"]["ms_per_request"] == out["off"]["p95_ms"] == 3
    assert out["vote"]["times_pages"] == 31 / 3
    assert out["vote"]["unchanged_all_rounds"] == 63 and out["vote"]["same_all"] == 511
    for seq in zip(*(m.sequence(j) for j in range(1, 7)), strict=True):
        assert set(seq) == set(m.ARMS)
    with pytest.raises(AssertionError):
        m.summarize(log[1:])


def test_selection_independent_of_labels():
    def record(name, i, **more):
        return dict(section=name, index=i, **more)

    table = [record("baidu", i, strict=bool(i % 2)) for i in range(80)]
    for name in ["en", "zh"]:
        shift = int(name == "zh")
        table.extend(record(name, i, identity=i + shift, paragraph=i + shift) for i in range(28))
        table.extend(record("extra", i + shift * 20, language=name) for i in range(20))
    order = m.roster(table)
    assert order[15:18] == [("baidu", 31), ("en", 1), ("zh", 0)]
    assert order[-1] == ("extra", 27)
    with pytest.raises(ValueError):
        m.roster(table[:-13])


@torch.inference_mode()
def test_both_timers_are_the_same_visual_computation():
    torch.manual_seed(10)
    net = Votes(Selector("shift")).eval().requires_grad_(False)
    artist = Shaper()
    q, p = map(
        lambda t: artist(t).cells.strip_labels(), ("篆書？", "甲骨文，金文，篆書。 glyph/123" * 5)
    )
    for arm, layer in [("vote", net), ("off", net.reader)]:
        reader = m.Reader(layer)
        raw, _ = m.one(reader, arm, [(q, p)], torch.device("cpu"), False)
        replay, parts = m.one(reader, arm, [(q, p)], torch.device("cpu"), True)
        assert raw == replay and all(t > 0 for t in parts.values())
        assert ("interior" in parts) == (arm == "vote")
        oracle = dict(
            left=raw.left,
            right=raw.left + len(raw.visual),
            edges=b64encode(raw.edges).decode(),
            picture=raw.visual.fingerprint,
        )
        assert m.verify(replay, oracle, p)["equal"]
        oracle["right"] += 1
        assert not m.verify(replay, oracle, p)["equal"]
