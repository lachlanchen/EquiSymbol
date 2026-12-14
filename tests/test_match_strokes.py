"""Small, explicitly untrained feature fixtures for the public picture return boundary."""

from __future__ import annotations

import base64
from dataclasses import asdict, replace
from hashlib import sha256
import json

import pytest
import torch
from PIL import Image, ImageDraw

from radial import match_strokes as app
from radial.stream_folio import Folio
from radial.stream_stroke_recurrence import Strokes, to_bytes


def setup(tmp_path):
    torch.manual_seed(20270201)
    torch.set_num_threads(1)
    raw = to_bytes(Strokes().eval())
    path = tmp_path / "dummy.bin"
    path.write_bytes(raw)
    pin = sha256(raw).hexdigest()
    return ["--eye", str(path), "--sha256", pin]


def build_mark(tmp_path):
    p = tmp_path / "unknown.png"
    img = Image.new("RGBA", (25, 31), (233, 234, 235, 12))
    draw = ImageDraw.Draw(img)
    draw.line([1, 4, 21, 7, 14, 10, 11, 20], width=3, fill=(7, 9, 110, 255))
    img.save(p)
    return str(p)


def call(args):
    _, opts = app.arguments(args)
    r = app.run(opts)
    info = json.loads((opts.output / "result.json").read_text())
    assert info["answer_sha256"] == r["pictures"]
    assert info["files"]["addresses.bin"] == info["packet_sha256"]
    for name, fingerprint in info["files"].items():
        assert fingerprint == sha256((opts.output / name).read_bytes()).hexdigest()
    return info


def test_stream_round_trip(tmp_path):
    base = setup(tmp_path)
    pic = build_mark(tmp_path)
    red = tmp_path / "returned"
    args = base + ["--bank", "xy", "--query", "y", "--query-glyph", pic, "--output", str(red)]
    r = call(args)
    assert r["reading"]["cells"] == ["y", None] and r["reading"]["native_ids"] is None
    assert r["input_sha256"] == r["answer_sha256"]
    original = Folio.read((red / "answer-000.png").read_bytes())
    with Image.open(pic) as im:
        assert original.cells[1].rgba == im.tobytes()
    with pytest.raises(FileExistsError):
        call(args)
    again = call(
        base
        + [
            "--bank",
            "yx",
            "--query-stream",
            str(red / "answer.html"),
            "--output",
            str(tmp_path / "back"),
        ]
    )
    assert r["answer_sha256"] == again["input_sha256"] == again["answer_sha256"]
    assert again["reading"]["cells"] == [None, None]
    blue = call(
        base + ["--bank", "xy", "--query-glyph", pic, "--forced", "--output", str(tmp_path / "forced")]
    )
    assert blue["positions"][0]["action"] == "reference"
    assert blue["answer_sha256"] == blue["proposal_sha256"]


def test_bound_profile(tmp_path):
    args = setup(tmp_path)
    p = tmp_path / "sample.json"
    pic = build_mark(tmp_path)
    scope = ["--bank-glyph", pic, "--bank", "O", "--query-glyph", pic]
    s = call(args + scope + ["--output", str(tmp_path / "sample")])
    profile = app.Rule(s["eye"], s["bank_sha256"], "cosine", 0.75)
    p.write_text(json.dumps(asdict(profile)))
    t = call(args + scope + ["--profile", str(p), "--output", str(tmp_path / "a")])
    assert t["positions"][0]["action"] == "reference" and t["positions"][0]["address"] == 0
    assert t["reading"]["text"] is None
    with pytest.raises(ValueError, match="profile"):
        call(
            args
            + [
                "--query-glyph",
                pic,
                "--bank",
                "O",
                "--bank-glyph",
                pic,
                "--profile",
                str(p),
                "--output",
                str(tmp_path / "b"),
            ]
        )
    with pytest.raises(ValueError, match="package"):
        call([*args[:-1], "0" * 64, *scope, "--output", str(tmp_path / "invalid")])
    with pytest.raises(ValueError):
        replace(profile, cutoff=float("nan"))
    assert not (tmp_path / "invalid").exists()


def test_byte_and_token_parts(tmp_path):
    args = setup(tmp_path)
    parts = [s for s in "字".encode()]
    bytepath = tmp_path / "byte.json"
    bytepath.write_text(json.dumps([base64.b64encode(bytes([b])).decode() for b in parts]))
    txt = "字A"
    tok = tmp_path / "tok.json"
    tok.write_text(json.dumps(app.tokens.vocabulary().encode(txt)))
    out = call(
        args
        + [
            "--bank-tokens",
            str(tok),
            "--query-bytes",
            str(bytepath),
            "--query",
            "A",
            "--output",
            str(tmp_path / "mixed"),
        ]
    )
    assert out["reading"]["text"] == txt and out["reading"]["native_ids"] == json.loads(tok.read_text())
    assert out["answer_sha256"] == out["input_sha256"]
    assert out["query"][0]["pieces"][0] == [[0, 0, 1], [1, 0, 1], [2, 0, 1]]
    # Compare the inputs in identical typesetting runs. Splitting a run can change the font.
    as_one = call(
        args + ["--bank-tokens", str(tok), "--query", txt, "--output", str(tmp_path / "one-part")]
    )
    assert as_one["bank_sha256"] == as_one["input_sha256"] == as_one["answer_sha256"]
    assert as_one["reading"] == out["reading"]


def test_same_ink_does_not_authorize_a_different_address(tmp_path):
    marker = build_mark(tmp_path)
    eye = setup(tmp_path)
    image = app.tokens.build(app.GlyphInput(), [("--glyph", marker)])
    bank = app.tokens.build(app.GlyphInput(), [("--glyph", marker), ("--glyph", marker)])
    _, opts = app.arguments(eye + ["--output", str(tmp_path / "m")])
    client = app.Album(*app.load(opts.eye, opts.sha256), bank.visual)
    reply, options, _ = client.read(
        image.visual, profile=app.Rule(client.eye, client.sha, "cosine", 0.1)
    )
    assert options[0].lead == 0 and reply.ids == (2,)
    with pytest.raises(ValueError):
        app.after(replace(reply, ids=(0,)), bank, image, False)
