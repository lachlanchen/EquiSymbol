import numpy as np
from itertools import product

from radial.stream_scalar import Reading, split
from research import measure_stream_scalar as dev
from research import emit_stream_scalar as out
from research import check_stream_scalar as verify
from radial.stream_codec import StreamCodec, START, USER, END, ASSISTANT


def test_second_unranking():
    for d in product(range(181), range(96), range(64)):
        assert split(ord(verify.letter(d))) == d


def test_empty_token_position_and_boundary():
    codec = StreamCodec.load(dev.direct.fit.data.base.CODE)
    text = "字𒀭 字靈"
    ids = codec.encode(text)
    y = np.array([0] + [v for j in ids for v in (j + 1, 0, 0)], np.int32)
    assert dev.recover(codec, y) == text.encode()


def test_segmented():
    codec = StreamCodec.load(dev.direct.fit.data.base.CODE)

    def picture(text):
        return Reading(None, tuple(split(ord(x)) for x in text), tuple([-1.0] * len(text)))

    items = [
        dict(
            id=str(i),
            donor=str(1 - i),
            task="read",
            lang="en",
            prompts=[[0], [0]],
            questions=["why", "where"],
            ask=["A", "B"],
            print=str(i),
            camera=dict(clean=dict(file="c"), noisy=dict(file="n")),
        )
        for i in (0, 1)
    ]
    values = {
        k: picture(v) for k, v in zip("01ABcn", ["A", "B", "what", "when", "given", "new"], strict=True)
    }
    # Match the fixed campaign size with repeated synthetic fields.
    translations = [
        dict(id="s", donor="s", task="translate", lang="en", prompts=[[0]], questions=[], print="n")
    ]
    queue, pool = out.requests(codec, items * 86 + translations * 256, values)
    assert list(queue[0]["ids"]) == [START, USER] + codec.encode("A") + codec.encode(
        "\n"
    ) + codec.encode("why") + codec.encode("\nAnswer briefly using the passage.") + [END, ASSISTANT]
    assert len(pool["read"]) == 1720 and len(pool["translate"]) == 512
    assert queue[1]["source"] == "1"
    assert queue[2]["question"] == "A"
    assert queue[3]["source"] == "c"
    assert queue[4]["source"] == "n"
