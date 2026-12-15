import sys
import subprocess
import pytest
from radial.ilm.tokens import Pieces, vocabulary, partner_bytes
from radial.ilm.language import Input
from radial.ilm.records import Media
from radial import stream_token_marks as old


def test_preserves_legacy_sources():
    layer = Input("trained")
    for s in ["e\u0301", "甲骨文 A", "اَلْعَرَبِيَّةُ", "wood\r\n木", "A\U00020000"]:
        ids = vocabulary().encode(s)
        for p, q in (
            (Pieces.native(ids), old.Pieces.native(ids)),
            (
                Pieces.external([bytes([x]) for x in s.encode()]),
                old.Pieces.external([bytes([x]) for x in s.encode()]),
            ),
        ):
            assert (p.digest, p.boundary, p.kind) == (q.digest, q.boundary, q.kind)
            offsets = tuple(range(len(s) + 1))
            assert p.text == s and p.coordinates(offsets) == q.coordinates(offsets)
            assert layer.stream(p) == layer.stream(q)
            assert layer.stream(p).visual == layer.stream(s).visual


def test_no_training_dependencies():
    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            r"""
import sys
sys.modules["torch"]=None
from radial.ilm.language import Input,Model,Pieces
from radial.ilm.__main__ import parser
net=Model(layer=Input("trained"))
from radial.ilm.records import Media
assert net.stream(Pieces.native([10941,441])).projection.text=="Willow"
print(net.read("x",Media(net.input).field([{"text":"甲"}])).projection.text)
""",
        ]
    )
    assert result.decode().strip() == "甲"


def test_optional_partner():
    try:
        q = partner_bytes()
    except FileNotFoundError:
        pytest.skip("Local Qwen3-VL tokenizer absent")
    earlier = old.partner_bytes()
    assert q.words == earlier.words
    for text in ["绿榕树不变", "<|im_start|> é\ne\u0301!", "हिंदी", "\U00020000"]:
        assert q.encode(text) == earlier.encode(text)
        assert Pieces.partner(q.encode(text)).text == text


def test_media(tmp_path):
    (tmp_path / "tokens").write_text("[10941,441]")
    (tmp_path / "book").write_text("!字", encoding="utf8")
    origin = Input()
    m = Media(origin, root=tmp_path)
    compound = m.field([{"tokens": [10941, 441]}, {"file": "book"}])
    assert compound.projection.text == "Willow!字"
    assert compound == Media(origin).command(
        [("--tokens", str(tmp_path / "tokens")), ("--file", str(tmp_path / "book"))]
    )
    with pytest.raises(ValueError):
        m.field({"file": str(tmp_path / "book")})
    with pytest.raises(ValueError):
        Media(origin).field({"file": "book"})
    (tmp_path / "link").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError):
        m.field({"file": "link"})
    with pytest.raises(ValueError):
        m.field({"tokens": [16383]})
    with pytest.raises(ValueError):
        m.field({"bytes": ["Z==="]})
    with pytest.raises(ValueError):
        m.field({"bytes": ["5Q=="]})
