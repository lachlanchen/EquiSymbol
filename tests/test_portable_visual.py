"""Exercise image transport and a minimal export without learned model access."""

import json
from types import SimpleNamespace
import pytest
from equisymbol import single as cli
from radial.stream_folio import Glyph, Folio
from research.one_model import directory as d


def test_uncoded_picture(tmp_path, monkeypatch):
    a = Glyph(3, 1, bytes([2, 6, 8, 255, 9, 7, 23, 0, 1, 2, 9, 224]))
    b = Glyph(1, 1, bytes([0, 0, 0, 255]))
    original = Folio((a, b, a))
    working = Folio((a, b, b))
    raw = SimpleNamespace(
        doc=SimpleNamespace(index=[dict(start=0, boxes=[[1, 0, 4, 1]])]),
        segments=lambda _: iter([original]),
    )
    view = SimpleNamespace(segments=lambda _: iter([working]))
    scene = SimpleNamespace(original=raw, working=view)

    class Scene:
        original = scene.original
        working = scene.working

        def __len__(self):
            return 3

    monkeypatch.setattr(cli, "compose", lambda *args: Scene())
    dest = tmp_path / "out"
    model = SimpleNamespace(inventory=lambda: dict(total=0))
    args = cli.parser().parse_args(
        ["stream", "--source", "abc", "--output", str(dest), "--pictures-only"]
    )
    report = cli.run(model, args)
    assert report["boxes"][0]["boxes"] == [[1, 0, 4, 1]]
    assert cli.unpack((dest / "original.html").read_bytes()) == original
    assert cli.unpack((dest / "working.html").read_bytes()) == working
    assert "spelling" not in report
    with pytest.raises(FileExistsError):
        cli.run(model, args)


def test_sheet_order(monkeypatch):
    a = Glyph(1, 1, b"\x03\x25\x28\xff")
    b = Glyph(1, 1, b"\xc1\x4f\x70\xee")
    full = Folio((a, b, a, b, a))
    encode = cli.sheet

    def small(v):
        if len(v) > 2:
            raise cli.InvalidPage("short")
        return encode(v)

    monkeypatch.setattr(cli, "sheet", small)
    parts = list(cli.sheets(full))
    assert len(parts) == 3
    assert tuple(g for _, wire in parts for g in cli.unpack(wire).cells) == full.cells


def model(path, reuse):
    path.mkdir()
    state = path / "state.safetensors"
    state.write_bytes(b"fixture")
    spec = dict(state=d.digest(state), configuration=dict(scanner="joint", reuse=reuse))
    if reuse:
        table = path / "optical.bin"
        table.write_bytes(b"measurement")
        spec["sources"] = dict(optical=d.digest(table))
    p = path / "model.json"
    p.write_text(json.dumps(spec))
    return d.digest(p)


@pytest.mark.parametrize("reuse", [True, False])
def test_inventory(tmp_path, reuse):
    src = tmp_path / "model"
    dst = tmp_path / "product"
    pin = model(src, reuse)
    key = d.build(dst, src, pin)
    listing = d.check(dst, key)["files"]
    assert not any(".local" in k for k in listing)
    assert ("model/optical.bin" in listing) == reuse
    weights = {k for k in listing if k.endswith(".safetensors")}
    assert weights == {"models/glyph-stream/reading/cuts/eye.safetensors", "model/state.safetensors"}
    with pytest.raises(FileExistsError):
        d.build(dst, src, pin)
    (dst / "model/state.safetensors").write_bytes(b"different")
    with pytest.raises(ValueError):
        d.check(dst, key)
    assert (src / "state.safetensors").read_bytes() == b"fixture"


def test_spoiled_input(tmp_path):
    src = tmp_path / "model"
    pin = model(src, True)
    out = tmp_path / "export"
    (src / "optical.bin").write_bytes(b"changed")
    with pytest.raises(ValueError):
        d.build(out, src, pin)
    assert not out.exists()
