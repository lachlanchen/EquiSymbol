"""Cover a long text, then invert the visual evidence handed back to a caller."""

from time import perf_counter
import pytest
from PIL import Image, ImageDraw
import torch
from torch import nn
from radial.stream_folio import Glyph, Folio
from equisymbol.reading_on import quote as a


def test_cover_all_short_spans():
    for n in (1, 8, 48, 224, 225, 382, 384, 385, 4000, a.MAX):
        raw = b"".join(i.to_bytes(128, "little") for i in range(n))
        seq, offsets = a.starts(raw)
        assert len(seq) == len(set(seq))
        assert all(
            raw[128 * i : 128 * j] == w for (i, j), w in zip(offsets, seq, strict=True)
        )
        assert all(
            any(i <= u and min(n, u + 48) <= j for i, j in offsets) for u in range(n)
        )


def test_identical_views_keep_first():
    seq, offsets = a.starts(b"A" * 128 * (224 + 160 * 6))
    assert offsets == [(0, 224)] and len(seq) == 1
    with pytest.raises(ValueError):
        a.starts(b"X" * 129)


def decisions():
    return dict(
        evidence=0,
        window=1,
        start=75,
        end=77,
        log_window=-0.54,
        log_selected=-0.9,
        log_joint=-2.3,
        log_other=-3.4,
    )


def test_independent_evidence_and_copy():
    s = "学" * 235 + "英语" + "文" * 20
    p = a.picture(s, None)
    q = a.picture("学什么？", None, question=True)
    views, spans = a.starts(p.bits)
    assert len(views) == 2
    scene = a.cut(decisions(), spans)
    assert scene["answer"] == (235, 237) and scene["evidence"] == (0, 224)
    assert scene["quotation"] == (160, len(s))
    result = a.emit(p, q, scene, {}, perf_counter())
    assert result.report["copy"] == "英语"
    raw = result.files["source.eqg"]
    assert a.picture(raw, None).bits == p.bits
    assert a.reading.opaque(result.files["answer.eqg"]).cells == tuple(
        map(a.lens.paint, "英语")
    )
    with pytest.raises(ArithmeticError):
        a.cut(decisions() | dict(end=101), spans)


def test_unnamed_coloured_mark_survives():
    pic = Image.new("RGBA", (36, 41), (255, 90, 90, 0))
    ImageDraw.Draw(pic).ellipse((4, 8, 30, 34), fill=(20, 40, 60, 230))
    wanted = Glyph.from_image(pic)
    marks = Folio((a.lens.paint("图"), wanted))
    enc = a.Carrier.make(a.lexicon(), marks).payload
    page = a.picture(enc, None)
    scene = a.cut(decisions() | dict(window=0, start=1, end=2), [(0, 2)])
    reply = a.emit(page, a.picture("?", None), scene, {}, perf_counter())
    assert reply.report["copy"] is None
    assert a.reading.opaque(reply.files["answer.eqg"]) == Folio((wanted,))


def test_empty_question_and_invalid_input():
    for s in ("", " ", "\n", "一" * 81):
        with pytest.raises(ValueError):
            a.picture(s, None, question=True)
    with pytest.raises(ValueError):
        a.picture("一" * 8193, None)


def test_upper_layers_are_private():
    model = nn.Module()
    model.register_buffer("marker", torch.ones(3, 768))
    model.reader = nn.Module()
    model.reader.body = nn.ModuleList([nn.Linear(2, 2) for _ in range(11)])
    model.reader.ends = nn.Linear(2, 2)
    model.eval().requires_grad_(False)
    new = a.parameters(model)
    assert not any(p.requires_grad for p in model.parameters())
    assert new.language.marker is model.marker
    for k, (before, after) in enumerate(
        zip(model.reader.body, new.language.reader.body, strict=True)
    ):
        assert (before.weight is after.weight) == (k < 6)
    new.install({k: torch.zeros_like(v) for k, v in new.adapted().items()})
    assert model.reader.ends.weight.count_nonzero() > 0
    assert new.language.reader.ends.weight.count_nonzero() == 0


def test_browser_payload_inverts_and_refuses_wrong_boxes():
    import ilm_client
    from equisymbol.document_eye import desk, passage_quote

    docs = a.picture("字" * 235 + "英语" + "文" * 20, None)
    loc = a.cut(decisions(), a.starts(docs.bits)[1])
    out = a.emit(docs, a.picture("语言", None), loc, {}, perf_counter())
    instance = passage_quote.envelope(out)
    delivery = dict(desk.encode(instance), seconds=0.01)
    msg = ilm_client._checked(delivery)
    assert msg.text == "英语" and msg.summary()["range"] == [235, 237]
    delivery["record"]["boxes"][0] = [1, 2, 3, 4]
    with pytest.raises(ilm_client.ReadingError):
        ilm_client._checked(delivery)
