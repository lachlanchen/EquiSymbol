from types import SimpleNamespace
from io import BytesIO
from pathlib import Path
import json
import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol import read_with_evidence as cli, evidence_room as at
from equisymbol.visual_dialogue import reading, surface, answer_scene as a, ink
from equisymbol.visual_dialogue.workspace import decoded
from radial.stream_folio import png, Glyph, Folio


def test_inputs(tmp_path):
    for mode in ("image", "tokens", "glyphs", "text"):
        v = cli.arguments(
            [
                "--evidence",
                "--page",
                "here.png",
                "--" + mode,
                "question",
                "--out",
                str(tmp_path / "new"),
            ]
        )
        assert v.evidence and v.parts == [("--" + mode, "question")]
    assert not cli.arguments(["--serve"]).evidence
    for opt in (
        ["--serve"],
        ["--text", "?", "--out", "new"],
        ["--limit", "128"],
        ["--short", "detail"],
    ):
        with pytest.raises(SystemExit):
            cli.arguments(["--evidence"] + opt)
    loc = a.photograph(png(Image.new("RGB", (6, 9), "red")))
    assert loc.size == (6, 9)
    for thing in (
        Folio((Glyph.from_image(loc),)),
        reading.take(Folio((Glyph.from_image(loc),))),
    ):
        assert a.photograph(thing).tobytes() == loc.tobytes()


def test_blend():
    rng = np.random.default_rng(466)
    xy = rng.random((3511, 2)) * 0.7
    boxes = np.column_stack((xy, xy + 0.2)) * [138, 177, 138, 177]
    p, atoms = a.print_location.edges(rng.random((35, 5)), (5, 7))
    logits = a.location(boxes, (138, 177), p, atoms, "cpu")
    for k in (0, 2047, 2048, len(xy) - 1):
        center = xy[k] + 0.1
        sides = atoms[:, 2:] - atoms[:, :2]
        d = np.abs(atoms[:, 2:] + atoms[:, :2] - center * 2) / (0.24 + sides)
        diff = np.abs(np.log((sides + 0.012) / 0.212))
        log = np.log(0.001 + p @ np.exp(-2 * (d + 0.45 * diff).sum(1)))
        assert abs(log - logits[k]) < 1e-12
    w, h = a.select(
        SimpleNamespace(
            blank=np.array([0.0, 1.0, 3.0]), ids=[5, 7, 6], boxes=np.eye(3)
        ),
        np.array([3.5, 1.0, 0.0]),
        np.zeros(3),
    )
    assert w["site"] == 5 and h["site"] == 6
    bad = p.copy()
    bad[0] += 1
    with pytest.raises(ArithmeticError):
        a.location(boxes, (138, 177), bad, atoms, "cpu")


def test_identity_and_issued_ink(monkeypatch, tmp_path):
    im = Image.fromarray(
        np.random.default_rng(466).integers(0, 256, (56, 82, 3), np.uint8)
    )
    x = reading.spelled("松")
    pack = reading.Carrier.make(reading.lexicon(), x)
    ans = surface.Answer((surface.Stroke(x, "join", 1),), (77,), pack, "松", "close")
    mock = SimpleNamespace(net=object(), proc=object())
    edges = SimpleNamespace(reader=mock, mode="distribution", net=None, pin="x")
    eye = SimpleNamespace(net=SimpleNamespace(sites=torch.zeros(1)), pin="y")
    scene = SimpleNamespace(
        view=im.size,
        boxes=np.array([[1, 5, 33, 36], [41, 18, 65, 37]]),
        ids=np.array([4, 6]),
        blank=np.array([0.1, 0.2]),
    )
    monkeypatch.setattr(a.region, "request", lambda *_: 123)
    monkeypatch.setattr(
        a.region, "scan", lambda *_, **kw: (ans, np.ones((1, 8), np.float16), (1, 1))
    )
    monkeypatch.setattr(a.regional_evidence, "prepare", lambda *_: None)
    monkeypatch.setattr(a.print_location, "raw", lambda *_: np.zeros((1, 5)))
    monkeypatch.setattr(a.field, "inspect", lambda *_: scene)

    def observe(net, s, q, kind):
        assert kind == "answer" and q == reading.opaque(pack.payload)
        return np.zeros(8, np.uint8), np.array([0.0, 80.0])

    monkeypatch.setattr(a.field, "observe", observe)
    typed = reading.take("Where?")
    q, add = a.printed(typed)
    assert add and not a.printed(q)[1]
    raw = reading.take(Folio((Glyph.from_image(im),)))
    assert a.printed(raw) == (raw, False)
    r = a.read(mock, edges, eye, typed, png(im), dict(parameters=3))
    target = tmp_path / "out"
    saved = r.save(target)
    assert json.loads((target / "reply.json").read_bytes())["trace"] == saved["trace"]
    assert saved["trace"]["request"] == ink.visual_hash(q.picture())
    assert saved["trace"]["box"] == [41, 18, 65, 37]
    gui = at.present(r)
    for key, item in (("answer", "writing"), ("evidence", "source")):
        for ext, attr in (("png", "png"), ("eqg", "stream")):
            data = (target / (key + "." + ext)).read_bytes()
            assert gui[item]["digest"] == saved["files"][key + ".eqg"]
            assert data == decoded(gui[item][attr])
            if key == "evidence" and ext == "png":
                pic = Image.open(BytesIO(data)).convert("RGB")
                assert pic.tobytes() == im.crop((41, 18, 65, 37)).tobytes()
    assert b"evidence.js" in at.shell(False)
    assert Path(target / "answer.eqg").read_bytes() == pack.payload
