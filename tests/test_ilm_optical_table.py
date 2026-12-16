"""Full-precision table transport, alias behavior and changed paintings."""

from hashlib import sha256
import torch
import pytest
from test_visual_language import files, system  # noqa: F401

from equisymbol import visual_cache as fast
from equisymbol import visual_features as vision
from radial.stream_folio import Glyph, Folio


def table(cells, rows):
    raw = fast.encode(cells, rows)
    assert len(raw) == len(cells) * 512 + 32
    return fast.Table.restore(cells, raw, sha256(raw).hexdigest())


def test_all_thumbnail_values_and_header():
    glyphs = [Glyph(1, 2, bytes(range(8))), Glyph(2, 1, bytes(range(8)))]
    y = torch.randn(2, 384).half().float()
    y[:, 128:] = (torch.arange(256, dtype=torch.float32) / 255).half().float()
    t = table(glyphs, y)
    assert torch.equal(t.rows, y)
    with pytest.raises(ValueError):
        fast.decode(glyphs[::-1], fast.encode(glyphs, y))
    with pytest.raises(ValueError):
        fast.Table.restore(glyphs, fast.encode(glyphs, y), "0" * 64)
    with pytest.raises(ValueError):
        table([glyphs[0], glyphs[0]], y)
    y[0, 128] = 0.01234567
    with pytest.raises(ValueError):
        fast.encode(glyphs, y)


def test_existing_alias_can_have_different_pixels(system):  # noqa: F811
    v = system.prepare("a!z").working.cells
    g = v[0]
    fresh = Glyph(g.width, g.height, g.rgba[:-1] + bytes([255 - g.rgba[-1]]))
    paints = fast.optical(system.context.eye, list(v))
    fixed = table(v, paints)
    state, n = fixed.lookup(system.context.eye, [v[0], fresh, v[-1], fresh])
    assert n == 2
    assert torch.equal(state[[0, 2]], paints[[0, 2]])
    assert torch.equal(state[1], state[3])
    with pytest.raises(ValueError):
        fast.Table.restore(v, fast.encode(v, paints) + b"x", fixed.signature)


def test_equivalence_and_unequal_identity_features(system):  # noqa: F811
    typed = system.prepare("What is rain water?").working.visual
    cells = list({g.digest: g for g in typed.cells}.values())
    reference = fast.optical(system.context.eye, cells)
    different = Glyph(1, 1, bytes((0, 0, 0, 255)))
    # A synthetic row collision cannot collapse identity in the attention layout.
    prepared = table(cells + [different], torch.cat([reference, reference[:1]]))
    other = fast.PreparedReader(system.context, prepared)
    plain = Folio(tuple(cells[-4:]))
    data = [(typed, typed), (plain, typed)]
    direct = system.context.observe(data)
    measured = other.observe(data)
    assert torch.equal(measured.page.sizes, direct.page.sizes)
    assert torch.equal(measured.bank, direct.bank)
    assert other.new == 0
    exotic = Folio((different, cells[0], different))
    source = [(typed, exotic)]
    cells2, ids, sizes = fast.table(source)
    assert ids[-1] == ids[-3] and ids[-1] != ids[-2]
    assert torch.equal(other.observe(source).bank[ids[-1]], other.observe(source).bank[ids[-2]])
    assert len(cells2) == len(cells) + 1
    assert sizes == [len(typed), 3]
    a = vision.Space.build(system.context, register=tuple(cells))
    b = table(cells, reference).space(system.context)
    for x in ("observations", "keys", "slots", "labels"):
        assert torch.equal(getattr(a, x), getattr(b, x))


def test_compiled_public_read(tmp_path, system, monkeypatch):  # noqa: F811
    cells = tuple(system.prepare("alphabet spelling?word").working.visual.cells)
    monkeypatch.setattr(fast, "references", lambda: cells)
    bits = fast.encode(cells, fast.optical(system.context.eye, cells))
    file = tmp_path / "tests.bin"
    file.write_bytes(bits)
    m = fast.compile_reader(system, file, sha256(bits).hexdigest())
    assert m.inventory()["total"] == system.inventory()["total"]
    assert m.inventory()["optical_table"] == sha256(bits).hexdigest()
    for mode in ("aligned", "erased"):
        a = m.read("alphabet?", "spelling word", mode=mode)
        b = system.read("alphabet?", "spelling word", mode=mode)
        assert a.reply.origin == b.reply.origin and a.visual == b.visual and a.evidence == b.evidence
    assert m.context.new == 0
    answer = m.read("alphabet?", "spelling 𐎀")
    assert len(answer.visual) and m.context.new == 1
