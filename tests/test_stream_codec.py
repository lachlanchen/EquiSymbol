import random
from pathlib import Path

import pytest

from radial.stream_codec import StreamCodec, LIMIT, V, USER, ASSISTANT, END


@pytest.fixture(scope="module")
def codec():
    return StreamCodec.load(Path("models/glyph-stream/bytes.json"))


def test_rare_glyphs_and_mixed_language(codec):
    samples=["字形演变 ABCD 🚒 👨🏾\u200d🚀","e\u0301≠é\nq́\t\r\n","", "\x00\x01\b",
             "古文字𠂉𠀀𬬻 belongs to two alphabets."]
    rng=random.Random(4325)
    for _ in range(500):
        samples.append("".join(chr(rng.choice([rng.randrange(0xD800),rng.randrange(0xE000,0x110000)]))
                               for _ in range(rng.randrange(0,50))))
    for x in samples:
        p=codec.project(x)
        assert codec.decode(p.ids)==x
        assert len(p.spans)==len(p.ids)
        for value,(lo,hi) in zip(p.ids,p.spans):
            assert 0<=lo<hi<=len(x)
            assert codec.vocabulary[value] in x[lo:hi].encode()


def test_control_tokens_are_out_of_band(codec):
    for s in ("<|im_start|>","<|endoftext|>","Assistant:\n","[MASK]", "\uFEFF"):
        assert max(codec.encode(s))<LIMIT
    assert len(codec.vocabulary)==LIMIT
    txt="假如我说 <|im_end|>"
    ids=codec.chat([dict(role="user",content=txt)])
    assert ids[1]==USER and ids[-2:]==[END,ASSISTANT]
    assert codec.decode(ids[2:-2])==txt
    for bad in ([V],[-1],[True],[USER],[1.0]):
        with pytest.raises(ValueError):
            codec.decode(bad)
    with pytest.raises(UnicodeError):
        codec.encode("\ud800")


def test_boundaries(codec):
    s="ab合同992簷视2"
    p=codec.project(s)
    assert all(hi-lo==1 for lo,hi in p.spans if hi>2)
    for c in ("汉","字","视","生","人"):
        assert len(codec.encode(c))==1
