"""Document to page to glyph API. A small CPU network exercises the writing path."""

from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as S
import json

from PIL import Image
from safetensors.torch import save
import torch
import pytest
import test_shared_reader
import test_reading_desk
from equisymbol import open_volume as v
from equisymbol.visual_dialogue import reading, layout
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon

loaded = test_shared_reader.loaded
clocked = test_reading_desk.owner


def draw(value):
    return Image.new("RGB", (111, 73), (value, 200, 50))


def test_folder_ingress_and_goldless_cache(tmp_path):
    f = tmp_path / "book"
    f.mkdir()
    with pytest.raises(ValueError):
        v.Folder(f)
    draw(7).save(f / "2.PNG")
    draw(17).save(f / "1.jpg")
    (f / "ignore.txt").write_bytes(b"irrelevant")
    with v.volume(f) as leaves:
        assert len(leaves) == 2 and leaves.label(0) == "1.jpg"
        assert leaves.read(1).getpixel((0, 0)) == (7, 200, 50)
        first = leaves.identity
    draw(8).save(f / "2.PNG")
    assert v.Folder(f).identity != first
    (f / "3.png").symlink_to(f / "2.PNG")
    with pytest.raises(ValueError):
        v.Folder(f)
    with pytest.raises(ValueError), v.volume(f / "1.jpg"):
        pass


def test_render_pdf_complete_pages(tmp_path):
    pytest.importorskip("pypdfium2")
    p = tmp_path / "book.pdf"
    draw(7).save(
        p, format="PDF", resolution=72, save_all=True, append_images=[draw(173)]
    )
    with v.volume(p) as book:
        assert len(book) == 2
        assert book.label(1) == "p. 2"
        a, b = book.read(0), book.read(1)
    assert a.size == b.size == (222, 146)
    assert b.getpixel((66, 42))[0] - a.getpixel((66, 42))[0] > 150
    assert v.pixels(1, (2, 3), (4, 2)) == [1, 0, 3, 1]
    assert v.pixels(1, (1, 3), (1, 1)) == [0, 0, 1, 1]
    with pytest.raises(IndexError):
        v.pixels(4, (2, 2), (4, 5))


def test_index_readback_and_invalidations(tmp_path):
    root = tmp_path / "index"
    binding = dict(book="digest", weight="old")
    codes = torch.arange(56, dtype=torch.uint8).reshape(-1, 8)
    rows = [
        v.Page("A", (18, 55), (1, 1), codes[:1]),
        v.Page("B", (20, 91), (2, 3), codes[1:]),
    ]
    v.store(root, binding, rows)
    assert (root / "pages.bin").stat().st_size == 56
    restored = v.recover(root, binding, 2, "cpu")
    for old, new in zip(rows, restored, strict=True):
        assert old.meta == new.meta and torch.equal(old.codes, new.codes)
    with pytest.raises(FileExistsError):
        v.store(root, binding, rows)
    with pytest.raises(ValueError):
        v.recover(root, dict(binding, weight="new"), 2, "cpu")
    with pytest.raises(ValueError):
        v.recover(root, binding, 1, "cpu")
    desc = root / "pages.json"
    original = json.loads(desc.read_bytes())
    changed = json.loads(desc.read_bytes())
    changed["pages"].reverse()
    desc.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="boundaries"):
        v.recover(root, binding, 2, "cpu")
    desc.write_text(json.dumps(original))
    (root / "pages.bin").write_bytes(bytes(56))
    with pytest.raises(ValueError, match="codes"):
        v.recover(root, binding, 2, "cpu")


@pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").is_file(),
    reason="needs the reader's local alphabet",
)
def test_issue_crop_cache_and_returned_glyphs(tmp_path, clocked, monkeypatch):
    base = clocked
    base.about["revision"] = "fixture"

    def write(q, *, page, arm, **kw):
        assert arm == "original"
        return base.read(q, page=layout.Page.take(v.ink.photo(page), ()), **kw)

    app = S(_gate=S(turn=nullcontext, base=base), about=base.about, write=write)
    marks = Carrier.make(lexicon(), reading.take("a?").glyphs)
    f = tmp_path / "pictures"
    index = tmp_path / "index"
    f.mkdir()
    (f / "a.eqg").write_bytes(marks.payload)
    draw(173).save(f / "b.png")
    draw(173).save(f / "c.png")
    weight = tmp_path / "dummy"
    weight.write_bytes(
        save(v.p.Alphabet(torch.zeros(4096), torch.ones(4096)).state_dict())
    )
    monkeypatch.setattr(v, "PATH", weight)
    expected = v.hashfile(weight)
    calls = []

    def hidden(base, image, limit):
        calls.append(limit)
        val = image.getpixel((4, 5))[0]
        h = torch.zeros((3, 4096))
        h[:, 0 if val == 173 or limit == v.p.REQUEST else 1] = 1
        return h, (1, 3)

    monkeypatch.setattr(v, "_hidden", hidden)
    doc = v.Folder(f)
    with pytest.raises(ValueError, match="Wrong visual"):
        v.VolumeReader(app, doc, expected="wrong")
    reader = v.VolumeReader(app, doc, index=index, expected=expected)
    assert calls == [512] * 3
    first, files = reader.ask("ok?", arm="original", limit=3)
    assert (
        first["path"] == "vision"
        and first["system"]["components"]["page_search"] == 1 << 20
    )
    assert "answer.eqg" in files and "answer.png" in files
    assert first["stop"] == "close"
    assert v.ink.photo(files["source.png"]).getpixel((4, 5))[0] == 173
    meta = first["retrieval"]
    assert meta["order"] == [2, 3, 1] and meta["tie"] and meta["selected"] == 2
    assert meta["bytes"] == 72 and not meta["cached"]
    assert all(first["files"][k] == sha256(b).hexdigest() for k, b in files.items())
    out = tmp_path / "output"
    v.exchange.save(out, first, files)
    caller = v.exchange.read("glyphs", out / "answer.eqg")
    cached = v.VolumeReader(app, doc, index=index, expected=expected)
    again, preview = cached.select(caller)
    assert again["cached"] and again["matches"][0]["page"] == meta["matches"][0]["page"]
    assert (
        again["scores"] == meta["scores"]
        and preview["source.png"] == files["source.png"]
    )
    assert calls == [512, 512, 512, 128, 128]
    draw(174).save(f / "b.png")
    with pytest.raises(ValueError, match="changed"):
        reader.select("ok?")
    with pytest.raises(ValueError, match="another reader"):
        v.VolumeReader(app, v.Folder(f), index=index, expected=expected)
