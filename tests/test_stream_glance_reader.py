from dataclasses import replace
import json

import torch
import numpy as np
from safetensors.torch import save_file
import pytest

from radial.stream_folio import Folio, Glyph
from radial.stream_glance_reader import Reader, Selector, measurements_digest, FOLDER
from radial.stream_unlabelled_reader import measurements
from radial.glyph_input import digest, GlyphInput
from radial.stream_ink_sheet import unpack
from radial.quote_glance import arguments, run


def pictures():
    rng = np.random.default_rng(82)
    return [Glyph(18, 29, rng.bytes(18 * 29 * 4)) for _ in range(16)]


def load():
    torch.manual_seed(99)
    return Reader(Selector("shift").requires_grad_(False).eval(), compiled=True)


def test_distinct_images_readback_labels_and_memory():
    m = load()
    cs = pictures()
    q = Folio(tuple(cs[:6]))
    page = Folio(tuple(cs[4:] + cs[4:]))
    cache = m.page(page)
    a = m.select(q, page)
    changed = Folio(tuple(replace(g, text="水", suggested="火", confidence=0.88) for g in page.cells))
    assert a == m.select(q, changed, cache) == m.select(q, page, cache)
    assert a.pictures == page.take(range(a.start, a.stop))
    new = Folio((cs[3], *cs[5:]))
    obs = m.observe([(q, new)], cache)
    assert measurements_digest(obs) == measurements_digest(m.observe([(q, new)]))
    assert m.select(q, new) == m.select(q, new, cache)


def test_same_visible_observations(monkeypatch):
    class Camera:
        training = False

        def parameters(self):
            yield torch.zeros(1)

    monkeypatch.setattr(
        "radial.stream_unlabelled_reader.embed", lambda net, views: torch.ones((len(views), 128))
    )
    cells = pictures()
    p = Folio(tuple(cells[5:]))
    pairs = [(Folio(tuple(cells[:1])), p), (Folio(tuple(cells[:9])), p)]
    expected = measurements(Camera(), pairs)
    reader = load()
    observed = reader.observe(pairs)
    assert all(torch.equal(a, b) for a, b in zip(expected.page, observed.page) if a is not None)
    assert torch.equal(observed.bank, expected.bank[:, 128:])
    with pytest.raises(ValueError):
        reader.observe([])
    with pytest.raises(ValueError):
        reader.predict([(Folio((cells[2],) * 460), Folio((cells[2],) * 501))])


def test_cli_images_and_no_projected_name(tmp_path, monkeypatch):
    m = load()
    monkeypatch.setattr(Reader, "load", lambda arm, fit, **options: m)
    glyph = pictures()[0]
    path = tmp_path / "unknown.png"
    glyph.original().save(path)
    first = tmp_path / "a"
    _, opts = arguments(
        [
            "--question",
            "Which mark?",
            "--source-glyph",
            str(path),
            "--fit",
            "example",
            "--packet",
            "--output",
            str(first),
        ]
    )
    answer = run(opts)
    page = Folio((glyph,))
    assert answer["reading"] == dict(text=None, native_ids=None, cells=(None,))
    assert GlyphInput().unpack((first / "answer.eqg").read_bytes()) == page
    assert unpack((first / "answer.html").read_bytes()) == page
    assert Folio.read((first / "answer-000.png").read_bytes()) == page
    second = tmp_path / "b"
    opts.source = [("--stream", str(first / "answer.eqg"))]
    opts.output = second
    opts.pictures_only = True
    assert run(opts)["reading"] is None
    assert (first / "answer.edge").read_bytes() == (second / "answer.edge").read_bytes()


def test_restore_changed_weights(tmp_path):
    net = load().layer
    w = tmp_path / "a.safetensors"
    save_file(net.state_dict(), str(w))
    info = dict(
        arm="shift",
        stage="find",
        steps=13575,
        total=13575,
        parameters=381666,
        file=w.name,
        weights=digest(w.read_bytes()),
    )
    manifest = tmp_path / FOLDER / "find-shift.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(info))
    pin = digest(manifest.read_bytes())
    assert Reader.load("shift", pin, root=tmp_path).fit == pin
    w.write_bytes(b"bad")
    with pytest.raises(ValueError):
        Reader.load("shift", pin, root=tmp_path)
