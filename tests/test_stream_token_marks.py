from base64 import b64encode
import json
import pytest
from types import SimpleNamespace
from radial.stream_token_marks import Pieces, vocabulary, build
from radial.glyph_input import GlyphInput
from radial.stream_codec import START


def overlap(tmp_path, encoded):
    file = tmp_path / "input.json"
    file.write_text(json.dumps(encoded))
    return str(file)


def test_native_byte_fallback_and_multi_scalar_shapes(tmp_path):
    text = "q\u0307 月光 the ocean"
    codec = vocabulary()
    engine = GlyphInput()
    a = build(engine, [("--text", text)])
    x = codec.encode(text)
    b = build(engine, [("--tokens", overlap(tmp_path, x))])
    file = overlap(tmp_path, [b64encode(bytes([v])).decode() for v in text.encode()])
    c = build(engine, [("--bytes", file)])
    assert a.visual == b.visual == c.visual
    assert any(len(row) > 1 for row in c.index[0]["pieces"])
    for message in (a, b, c):
        assert (
            message.interpret(SimpleNamespace(start=0, stop=len(a.visual), pictures=b.visual))[
                "native_ids"
            ]
            == x
        )
        assert "".join(message.readings) == text
    for p, blocks in ((b, [codec.vocabulary[i] for i in x]), (c, [bytes([v]) for v in text.encode()])):
        spans = p.index[0]["pieces"]
        for s, coords in zip(p.readings, spans, strict=True):
            assert b"".join(blocks[i][a:b] for i, a, b in coords) == s.encode()
        assert sum(k - j for row in spans for _, j, k in row) == len(text.encode())
    with pytest.raises(ValueError):
        a.interpret(SimpleNamespace(start=0, stop=1, pictures=a.visual.take([2])))


def test_answer_can_split_a_token(tmp_path):
    ids = vocabulary().encode("the")
    assert len(ids) == 1
    source = build(GlyphInput(), [("--tokens", overlap(tmp_path, ids))])
    assert source.index[0]["pieces"][1] == [[0, 1, 2]]
    r = source.interpret(SimpleNamespace(start=1, stop=2, pictures=source.visual.take([1])))
    assert r["text"] == "h" and r["native_ids"] == vocabulary().encode("h")


def test_illformed_incomplete_or_control():
    for ids in [[START], [False], [99999], [], ["10"]]:
        with pytest.raises(ValueError):
            Pieces.native(ids)
    for tokens in [[], [b""], [b"\xe4\xbc"], [b"u" * 20000], [b"x", 1]]:
        with pytest.raises(ValueError):
            Pieces.external(tokens)


def test_partner_content_without_an_lm(tmp_path):
    from radial.stream_token_marks import partner_bytes
    from radial.stream_visual_slots import ROOT

    if not (ROOT / "tokenizer.json").exists():
        pytest.skip("Requires the original local tokenizer only")
    words = partner_bytes()
    text = "q\u0307 长江與 River 𠀀"
    ids = words.encode(text)
    q = build(GlyphInput(), [("--qwen", overlap(tmp_path, ids))])
    assert q.visual == build(GlyphInput(), [("--text", text)]).visual
    assert q.index[0]["tokenizer"] == "qwen3-vl"
    result = q.interpret(SimpleNamespace(start=0, stop=len(q.visual), pictures=q.visual), partner=True)
    assert result["qwen_ids"] == ids and result["text"] == text
    for v in ([True], [151643], [151645], [151655], [-1], []):
        with pytest.raises(ValueError):
            Pieces.partner(v)
