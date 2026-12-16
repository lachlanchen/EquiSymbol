"""Disposable states exercise the complete product. No performance inference."""

from hashlib import sha256
import math
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from PIL import Image, ImageDraw, ImageFont

from equisymbol.context_reader import ContextReader
from equisymbol.glyph_projection import Posterior, RADIX, SIZE
from equisymbol.visual_language import VisualLanguage, small_pen, checkpoint
from equisymbol.model import Model
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import sheet, unpack
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_scalar import split


def glyphs():
    return Folio((Glyph(2, 3, bytes(range(24))), Glyph(1, 2, bytes([35, 6, 201, 255, 59, 81, 16, 255]))))


def test_neutral_projector_and_simplex():
    cells = glyphs()
    neutral = Posterior(cells, torch.zeros(2, sum(RADIX)))
    assert neutral.project().holes == (0, 1)
    assert max(abs(neutral.inner(neutral))).item() < 1e-14
    assert np.allclose(neutral.log_prob("甲💡"), -math.log(SIZE))

    def point(string):
        z = torch.full_like(neutral.logits, -500.0)
        for row, c in zip(z, string, strict=True):
            for digit, i in zip(row.split(RADIX), split(ord(c)), strict=True):
                digit[i] = 0
        return Posterior(cells, z)

    x, y = point("雨💡"), point("雨a")
    assert x.project().text == "雨💡"
    assert np.allclose(x.inner(y), [1, -1 / (SIZE - 1)])
    assert np.allclose(x.distance2(y), [0, 2 * SIZE / (SIZE - 1)])
    assert torch.allclose(x.log_prob("雨💡"), torch.zeros(2, dtype=torch.float64))
    assert y.project().tokens() == vocabulary().encode("雨a")
    with pytest.raises(ValueError):
        x.log_prob("x")
    with pytest.raises(ValueError):
        x.project(float("nan"))
    with pytest.raises(ValueError):
        Posterior(cells, torch.full_like(x.logits, float("inf")))

    # Full independent sum over 1,112,064 scalar addresses, including
    # surrogates in neither the expected nor produced answer alphabet.
    def explicit(t):
        a, b, c = [v.double().softmax(-1) for v in t.split(RADIX, -1)]
        return torch.einsum("bi,bj,bk->bijk", a, b, c).flatten(1)

    z = Posterior(cells, torch.randn_like(x.logits))
    w = Posterior(cells, torch.randn_like(x.logits))
    expected = SIZE / (SIZE - 1) * (explicit(z.logits) - explicit(w.logits)).square().sum(1)
    torch.testing.assert_close(z.distance2(w), expected, atol=1e-15, rtol=1e-12)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("joint")

    def bundle(m, path):
        save_file(m.state_dict(), path)
        return path, sha256(path.read_bytes()).hexdigest()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(33)
        ink = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
        return (
            *bundle(ContextReader(), folder / "reading.safetensors"),
            *bundle(small_pen.new_writer(ink), folder / "writing.safetensors"),
        )


@pytest.fixture(scope="module")
def system(files):
    return VisualLanguage.load(*files, arm="shared")


def test_actual_weights(files, system):
    c = system.inventory()
    assert c["total"] == 20732233
    assert c["learned_bytes"] == 4 * c["total"]
    assert c["shared_spelling"] == 460117 and c["camera_file"] == system.layer.eye.pin
    assert system.model.reader.reader is system.context
    assert system.writer.writer.camera is system.context.eye
    assert system.writer.readout.net is system.context.layer.names
    with pytest.raises(ValueError):
        VisualLanguage.load(files[0], "0" * 64, *files[2:], arm="direct")
    with pytest.raises(ValueError):
        VisualLanguage.load(*files[:3], "a" * 64, arm="direct")


def test_cue_and_camera(system):
    line = Image.new("L", (530, 68), 255)
    face = ImageFont.truetype("DejaVuSans.ttf", 28)
    ImageDraw.Draw(line).text((13, 12), "A blue boat sails home.", font=face, fill=0)
    scan = system.prepare(line)
    assert len(scan) > 5
    name = "山 river"
    t = system.prepare(name)
    tokens = Pieces.native(vocabulary().encode(name))
    assert t.working.visual == system.prepare(tokens).working.visual
    mixed = system.prepare(t, glyphs(), scan)
    q = system.read(tokens, mixed)
    assert q.evidence == mixed.original.visual.take(c.position for c in q.citations)
    for source in (line, scan, scan.working.visual):
        q1 = system.read(name, source)
        q2 = system.read(tokens, scan)
        assert q1.visual == q2.visual
    unknown = glyphs().take([0])
    reply = system.read("?", unknown)
    assert reply.visual == reply.evidence == unknown
    assert reply.reply.projection.holes == (0,)
    assert unpack(sheet(reply.visual)) == unknown
    assert system.posterior(unknown).original == unknown


def test_complete(system):
    x = system.complete("The blue moon.", [1, 9])
    y = system.complete("Txe blue @oon.", [1, 9])
    assert x.visual == y.visual and x.filled == y.filled
    assert x.visual == x.filled.take([1, 9])
    from unittest.mock import patch

    with patch.object(system.context.layer.names, "forward", side_effect=AssertionError):
        raw = system.complete("The blue moon.", [1, 9], pictures_only=True)
        assert raw.visual == x.visual and raw.spelling is None
    direct = system.posterior(x.visual)
    assert torch.equal(x.spelling.logits, direct.logits)
    z = system.inspect("The ", "blue moon.", [5])
    assert z.visual == system.complete("The blue moon.", [9]).visual
    assert not system.posterior(Folio(())).map().digits
    with pytest.raises(ValueError):
        system.complete("read", [1, 1])
    with pytest.raises(ValueError):
        system.inspect("The", "book", [True])


def test_open_generation(files, system):
    reference = Model.load(*files[2:], layer=system.layer)
    # Masking readings has no effect on neural action selection.
    left = system("Translate the text.\n", glyphs(), maximum=5)
    right = reference("Translate the text.\n", glyphs(), maximum=5, pictures_only=True)
    assert left.visual == right.visual
    assert left.reply.stop == right.reply.stop
    assert left.reply.trace["events"] == right.reply.trace["events"]
    assert left.reply.trace["readback"] == "learned"


def test_read_long(system):
    source = Folio(glyphs().cells * 530)
    for mode in ("erased", "aligned"):
        result = system.read("Question?", source, mode=mode)
        assert 1 <= len(result.visual) <= 96 and result.evidence == result.visual
        loc = result.citations[0].position
        assert source.take(range(loc, loc + len(result.visual))) == result.visual


def test_command_and_reentry(tmp_path, system, files):
    from equisymbol.ilm import parser, record
    import json

    common = [
        "--reader",
        str(files[0]),
        "--reader-sha256",
        files[1],
        "--writer",
        str(files[2]),
        "--writer-sha256",
        files[3],
        "--arm",
        "shared",
    ]

    def call(key, task, *args):
        p = parser().parse_args([task, *common, *args, "--output", str(tmp_path / key)])
        report = record(system, p)
        replay = json.loads((tmp_path / key / "result.json").read_text())
        assert json.loads(json.dumps(report)) == replay
        for name, stamp in report["files"].items():
            assert sha256((tmp_path / key / name).read_bytes()).hexdigest() == stamp
        return report

    read = call("first", "read", "--question", "Which?", "--source", "boat")
    assert read["status"] == "quoted" and read["exact_display"]["text"]
    follow = call(
        "second", "complete", "--source-ink", str(tmp_path / "first/answer.html"), "--hide", "0"
    )
    assert follow["filled"]["cells"] == read["answer"]["cells"]
    q = ["--question", "Translate.\n", "--question-ink", str(tmp_path / "second/filled.html")]
    step = call("third", "write", *q, "--maximum", "3")
    assert step["status"] == "generated"
    again = call(
        "fourth", "write", *q, "--maximum", "3", "--history", str(tmp_path / "third"), "--pictures-only"
    )
    assert "hypothesis" not in again and "exact_display" not in again


def test_interchangeable_camera(system, tmp_path, monkeypatch):
    from equisymbol import visual_features as camera
    from research.visual_features.train import seal

    target = tmp_path / "features.safetensors"
    fit = seal(camera.Camera(), target, dict(context=system.context.fit, arm="joint"))
    # Keep aliases in the cell stream. Only the visual feature matrix is deduplicated.
    sample = system.prepare(" a月aa人").working.cells
    build = camera.Space.build
    monkeypatch.setattr(camera.Space, "build", staticmethod(lambda reader: build(reader, sample)))
    joint = system.with_features(target, fit["weights"])
    detail = joint.inventory()
    assert detail["locked"] and detail["camera_mode"] == "joint"
    assert detail["total"] == 21156826
    assert detail["visual_cache"]["positions"] == 6 and detail["visual_cache"]["distinct"] == 4
    assert joint.writer is system.writer and joint.context is system.context
    assert joint.read("月", "人月ab").visual == system.read("月", "人月ab").visual
    assert joint.complete("月ab", [2]).visual == system.complete("月ab", [2]).visual
    assert system.inventory()["line_camera"] == 247220


def test_installed_default(tmp_path, files, system, monkeypatch):
    import os
    import json
    from equisymbol import ilm, visual_features
    from research.visual_features.train import seal
    from equisymbol.vision import PREDICT

    root = tmp_path / "ink"
    root.mkdir()
    for f, name in ((files[0], "reader"), (files[2], "writer")):
        os.link(f, root / (name + ".safetensors"))
    joint = seal(
        visual_features.Camera(), root / "joint.safetensors", dict(context=files[1], arm="joint")
    )
    spec = dict(
        format="equisymbol/visual/1",
        default_camera="local",
        weights=dict(reader=files[1], writer=files[3], local=PREDICT[1], joint=joint["weights"]),
        parameters=dict(local=20732233, joint=21156826),
    )
    raw = json.dumps(spec).encode()
    (root / "model.json").write_bytes(raw)
    h = sha256(raw).hexdigest()
    args = ilm.parser().parse_args(
        [
            "read",
            "--question",
            "Which?",
            "--source",
            "film",
            "--output",
            str(root / "out"),
            "--bundle",
            str(root),
            "--bundle-sha256",
            h,
        ]
    )
    assert ilm.restore(args).inventory() == system.inventory()
    with pytest.raises(ValueError):
        VisualLanguage.pretrained(directory=root)
    # Use a small reference set in the unit suite. The release replay checks every row.
    builder = visual_features.Space.build
    monkeypatch.setattr(
        visual_features.Space,
        "build",
        staticmethod(lambda reader: builder(reader, system.layer.eye.register[:60])),
    )
    with torch.inference_mode():
        loaded = VisualLanguage.pretrained(camera="joint", directory=root, checksum=h)
        assert loaded.inventory()["total"] == 21156826
        assert loaded.read("Which?", "water").visual == system.read("Which?", "water").visual
    args.writer = files[2]
    with pytest.raises(ValueError):
        ilm.restore(args)
    (root / "model.json").write_bytes(raw + b"\n")
    with pytest.raises(ValueError):
        VisualLanguage.pretrained(camera="local", directory=root, checksum=h)
