from random import Random
import pytest
from research.screen_stream_votes import (
    Index,
    src,
    norm,
    chats,
    incoming,
    StreamCodec,
    END,
    START,
    USER,
    PICTURE,
    ASSISTANT,
)


def test_block_filter_vs_exhaustive():
    rng = Random(19)

    def sample(n):
        return "".join(rng.choice("x甲8丁") for _ in range(n))

    a = sample(150)
    pairs = [("test", a), ("qq", a[13:77]), ("again", a), ("small", a[:63]), ("constant", "a" * 192)]
    bank = Index(pairs)
    examples = ["", a, "a" * 63, "a" * 64]
    for t in range(80):
        for n in (63, 64, 65):
            examples.append(sample(7) + a[t : t + n] + sample(6))
    for text in examples:
        want = {i for i, (_, p) in enumerate(pairs) if any(v in text for v in src.windows(p))}
        assert set(bank.scan(text)) == want


def test_normalized_episode_and_exact_question_and_role_boundary():
    codec = StreamCodec.load("models/glyph-stream/bytes.json")
    seq = [
        START,
        PICTURE,
        *codec.encode("其他事情"),
        END,
        USER,
        *codec.encode("请阅读 A, B!"),
        END,
        ASSISTANT,
        *codec.encode("秘密"),
        END,
    ]
    rows = incoming(seq, codec)
    assert rows == ["其他事情", "请阅读 A, B!"]
    index = Index([("a_b", "他事"), ("abc", "秘密"), ("AB", "情请")])
    found, counts = index.episodes([(chats.key(norm("AB")), rows)])
    assert found == dict(question={0, 2}, family={0, 2}, passage={0}, run=set())
    match, _ = index.original([dict(context="他事", qas=[dict(question="ABC!")])])
    assert match == dict(question={1}, passage={0}, run=set())
    with pytest.raises(ValueError):
        incoming(seq[:-1], codec)
    with pytest.raises(ValueError):
        incoming(seq + [USER, END], codec)
