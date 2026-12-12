import math

from PIL import Image
import pytest
import torch

from radial.stream_page_question import frame, views, Page
from radial.stream_partner import Plane
from radial.stream_folio import Folio, Glyph
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_decoding import Decoder
from radial.stream_pointer import AddressHead
from radial.stream_codec import END
from research.stream_exam_kit import native_codec
from research.grade_stream_ancient_qa import likelihood, pairs, score


def test_views_depend_on_raster_and_ignore_optional_spelling():
    pic = Image.new("RGB", (160, 200), "white")
    cell = Image.new("RGB", (8, 8), "purple")
    a = Glyph.from_image(cell, suggested="甲")
    b = Glyph.from_image(cell, suggested="乙")
    c = Glyph.from_image(pic, suggested="乙")
    features = []
    for x in (a, b, c):
        source = Page(pic, Folio((x,) * 5), "甲")
        parts, amount = views(source, "combined", max_cells=3)
        assert amount == {"cells": 5, "shown": 3}
        photo, ink = [p for p in parts if isinstance(p, Plane)]
        assert photo.kind == "picture" and ink.slots == 3
        features.append(ink.description()["pixels"])
    assert features[0] == features[1] != features[2]


def test_stops():
    assert score("乙", "cap", "乙")["stopped"] == 0
    assert score("乙", "cap", "乙")["similarity"] == 1
    assert score("乙", "eos", "乙")["strict"] == 1
    assert score(None, "eos", "乙")["strict"] == 0
    assert pairs([]) == {"eligible": 0}


def test_cjk_prefix():
    codec = native_codec()
    s = "文 \U00022323 " * 1200
    y = "读哪一行？"
    ids, flags, z = frame(codec, s, y)
    assert len(ids) + 127 <= 1024 and len(ids) == len(flags)
    assert z["original"] > z["kept"] > 0
    assert s.startswith(codec.decode(ids[2 : 2 + z["kept"]]))
    with pytest.raises(ValueError):
        frame(codec, "甲", y, capacity=12)


@pytest.mark.parametrize("pointer", [False, True])
@torch.inference_mode()
def test_causal_answer_including_stop(pointer):
    torch.manual_seed(76)
    codec = native_codec()
    net = StreamLM(
        LanguageConfig(width=32, heads=4, kv=2, hidden=32, depth=2, tail=8192, tail_rank=16)
    ).eval()
    head = AddressHead(32, 8).eval() if pointer else None
    decoder = Decoder(net, codec, head, compact=True)
    prefix, flags, _ = frame(codec, "甲乙丙乙", "首字？")
    y = [*codec.encode("甲乙丙"), END]
    all_at_once = likelihood(decoder, prefix, flags, y)
    ref = 0
    for token in y:
        ids = torch.tensor([prefix])
        h = decoder.hidden(ids, {})
        logits = decoder.readout(h[:, -1])
        if head:
            a = head.step(h[:, -1], head.key(h), logits, ids, torch.tensor([flags])).probability
        else:
            a = logits.softmax(-1)
        ref -= math.log(float(a[0, token]))
        prefix.append(token)
        flags.append(False)
    assert all_at_once == pytest.approx(ref, abs=2.0e-5)
