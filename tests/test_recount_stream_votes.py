from random import Random
import numpy as np
import pytest
from radial.stream_codec import StreamCodec, START, END
from research.recount_stream_votes import Independent, single
from research.stream_page_index import Index


def test_hits_on_every_block_boundary_and_both_ends_of_documents():
    codec = StreamCodec.load("models/glyph-stream/bytes.json")
    rng = Random(36145)

    def sample(n):
        return "".join(rng.choice("abcdefgh123克隱聲甲B. ") for _ in range(n))

    text = sample(330)
    extra = sample(106)
    removed = sample(63)
    chunks = [[START, *codec.encode(t), END] for t in [text, removed, extra]]
    table = Index(codec, [np.array(sum(chunks, []), "<u2")])

    def prepare(t):
        return "".join(chr(k) for c in t if (k := single(ord(c))))

    docs = [prepare(text), prepare(extra)]
    cases = [removed, "", "a" * 95, docs[0][-35:] + docs[1][:32]]
    for d in docs:
        for i in range(len(d) - 46):
            cases.extend([d[i : i + 46], d[i : i + 47], sample(i % 24) + d[i : i + 47] + sample(19)])
    engine = Independent(cases)
    stats, found = engine.run(table, 0, [(len(chunks[0]), len(chunks[1]))])
    assert stats["records"] == 2 and stats["glyphs"] == len(text) + len(extra)

    def literal(s):
        return any(s[i : i + 47] in d for d in docs for i in range(len(s) - 46))

    assert found.tolist() == [literal(prepare(c)) for c in cases]
    assert not found[0] and engine.run(table, 0, [])[1][0]
    with pytest.raises(ValueError):
        engine.run(table, 0, [(1, 8)])
