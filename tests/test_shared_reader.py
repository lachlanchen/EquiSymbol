from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from types import SimpleNamespace

from PIL import Image
import pytest
from safetensors.torch import save_file
import torch
from test_diagram_coupling_emit import small, plane, Alphabet

from equisymbol import sightline_model as site
from equisymbol.visual_dialogue import shared_reader as sr, network, reading, layout
from radial.stream_folio import Glyph, png


class Letters(Alphabet):
    def encode(self, text, add_special_tokens=False):
        base = super().encode(text, add_special_tokens=add_special_tokens)
        if isinstance(text, list):
            return base
        return [198 if ch == "\n" else tok for ch, tok in zip(text, base, strict=True)]

    def decode(self, ids, **kwargs):
        return "".join(
            "\n" if n == 198 else chr(n + 33) if n != 220 else " " for n in ids
        )


@pytest.fixture
def loaded(monkeypatch):
    torch.manual_seed(21)
    monkeypatch.setattr(sr.reading_field, "plane", plane)
    monkeypatch.setattr(sr.prompt.Plane, "prepare", staticmethod(plane))
    proc = SimpleNamespace(tokenizer=Letters())
    model = small()
    return sr.sightline.Reader(
        model,
        proc,
        dict(source="example", components=dict(backbone=500, camera=1)),
        eye=object(),
    )


@pytest.fixture
def page():
    img = Image.new("RGB", (72, 100), (230, 167, 90))
    return reading.take(layout.Page.take(img, ()))


def test_photo(loaded, page, tmp_path):
    with site.armed(loaded) as r:
        assert r.net is loaded.net and r.camera.eye is loaded.camera.eye
        with ThreadPoolExecutor(1) as work:
            assert work.submit(
                lambda: r.lock.acquire(timeout=0.25) and r.lock.release() is None
            ).result()
        marks = []
        reply = r.photograph(
            "How many?",
            page=page,
            phrase=True,
            sight=True,
            limit=3,
            before_feedback=lambda i, mark: marks.append((i, mark)),
        )
        meta = reply.save(tmp_path / "pictured")
        assert meta["path"] == "vision" and len(meta["grids"]) == 2
        assert marks == list(enumerate(reply.answer.decisions))
        assert reply.turn.question.spelling() == "How many?" + sr.SUFFIX
        vals = r.photograph(reply.turn.question, page=page, limit=3)
        assert vals.turn.lexical and len(vals.grids) == 1
        restored = reading.folder(tmp_path / "pictured" / "page")
        assert restored.picture().tobytes() == page.picture().tobytes()
        assert not r.photograph(page, page=restored, limit=1).turn.lexical
        with pytest.raises(ValueError):
            r.photograph(page, page=restored, phrase=True)
        with pytest.raises(ValueError):
            r.photograph("?", page=restored, limit=True)


def test_single_command_and_unnamed_alternatives(loaded, page, tmp_path):
    options = [
        reading.take(
            layout.Page.take(Image.new("RGB", (90 + i, 90), (50 * i, 80, 110)), ())
        )
        for i in range(4)
    ]
    with site.armed(loaded) as r:
        ask = "Find the colour."
        for name in ("printed", "three", "conventional", "crossed"):
            s = r.choose(ask, page=page, options=options, method=name)
            target = options[s.index]
            assert s.answer == target
            folder = tmp_path / name
            meta = s.save(folder)
            assert meta["task"] == "selection" and meta["option_text"] is None
            assert (folder / "plate.eqg").read_bytes() == (
                folder / "answer.eqg"
            ).read_bytes()
            assert meta["command"] == s.result.command.glyphs.fingerprint
            assert len(meta["raw"]) == len(list(folder.glob("sheet-*.png")))
            packet = reading.opaque((folder / "answer.eqg").read_bytes())
            assert packet.cells[0].rgba == Glyph.from_image(target.picture()).rgba
            assert reading.folder(folder / "answer") == s.answer
            assert (folder / "answer.png").read_bytes() == png(s.answer.picture())
            with pytest.raises(FileExistsError):
                s.save(folder)
        with pytest.raises(ValueError):
            r.choose(ask, page=page, options=options, method="typed")
        with pytest.raises(ValueError):
            r.choose(ask, page=page, options="ABCX")
        text = ["Blue", "White", "Yellow", "Gold"]
        sel = r.choose(ask, page=page, options=text, method="typed")
        rec = sel.save(tmp_path / "typed")
        assert rec["option_text"] == text[sel.index]
        assert sel.answer == sel.options[sel.index] == reading.take(text[sel.index])
        assert sel.answer.spelling() == text[sel.index]
        for method in ("typed", "printed", "three", "conventional", "crossed"):
            choice = r.choose(ask, page=page, options=text, method=method)
            i = choice.index
            assert choice.answer == choice.options[i] == reading.take(text[i])
            meta, files = choice.export()
            assert meta["preview_only"] == (method == "typed")
            assert files["answer.eqg"] == files[f"option-{i}/glyphs.eqg"]
            assert reading.opaque(files["plate.eqg"]) == sr.diagram.held(text[i]).glyphs
            assert files["answer.png"] == png(sr.diagram.raster(text[i]))
            assert files["plate.eqg"] != files["answer.eqg"]
        assert (tmp_path / "typed" / "typed.txt").read_text() == sr.diagram.lexical(
            ask, text
        )


def test_lease_and_exact_update(loaded, page, tmp_path, monkeypatch):
    init = network.Update
    monkeypatch.setattr(site.network, "Update", lambda m: init(m, blocks=1, rank=6))
    monkeypatch.setattr(site, "ROOT", tmp_path)
    trained = site.network.Update(loaded.net.model)
    with torch.no_grad():
        for p in trained.parameters():
            p.normal_(0, 0.1)
    path = tmp_path / "ink-prediction" / "test.safetensors"
    path.parent.mkdir()
    save_file(trained.state_dict(), path)
    n = sum(p.numel() for p in trained.parameters())
    pin = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(site, "ADAPTATIONS", {"test": (pin, n)})

    def hooks():
        return [
            h for module in loaded.net.modules() for h in module._forward_hooks.values()
        ]

    before = hooks()
    with pytest.raises(ZeroDivisionError):
        with site.armed(loaded, "test") as r:
            assert r.about["adapter_sha256"] == pin
            assert (
                r.about["components"]["adaptation"] == n
                and len(hooks()) == len(before) + 4
            )
            sample = r.photograph("Read the page.", page=page, limit=2)
            assert sample.about["arm"] == "test"
            raise ZeroDivisionError
    assert hooks() == before
    path.write_bytes(b"lost")
    with pytest.raises(ValueError, match="weights"):
        with site.armed(loaded, "test"):
            pass
    with pytest.raises(ValueError):
        site.restore(loaded, "unknown")


def test_missing_local_book(monkeypatch):
    monkeypatch.setattr(sr, "find_spec", lambda name: None)
    monkeypatch.setattr(site, "opened", lambda *a, **kw: pytest.fail("Model started"))
    with pytest.raises(SystemExit, match="Omit --drawings"):
        site.main(["--serve", "--drawings"])


def test_cli_flags(tmp_path):
    base = ["--text", "read", "--out", str(tmp_path / "reply"), "--page-text", "test"]
    args = site.arguments(
        base
        + [
            "--choose",
            "crossed",
            "--option",
            "A",
            "--option-file",
            "x.png",
            "--option",
            "B",
            "--option",
            "C",
        ]
    )
    assert args.alternatives[1] == ("--option-file", "x.png")
    for z in (
        ["--option", "X"],
        ["--photo", "--limit", "-1"],
        ["--phrase"],
        ["--serve"],
        ["--choose", "printed"],
    ):
        with pytest.raises(SystemExit):
            site.arguments(base + z)
