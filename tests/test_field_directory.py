from io import BytesIO

import numpy as np
import torch
from PIL import Image
import pytest

from equisymbol.document_eye import field_directory as d, field_sight as m
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph


def choices(*p):
    a = np.zeros((len(p), d.CELLS, 27), np.float16)
    a[:, 1:, 0] = 1
    a[:, 0, 1] = p
    a[:, 0, 2] = 1 - a[:, 0, 1]
    return a


def seeded(no_label=False):
    im = Image.fromarray(
        np.random.default_rng(73).integers(0, 256, (64, 211, 3), dtype=np.uint8)
    )
    f = [
        m.Field(1, (12, 8, 95, 20), (101, 8, 126, 20), 0.81, 0.991),
        m.Field(
            1, (7, 32, 116, 57), None if no_label else (129, 31, 150, 56), 0.69, 0.998
        ),
    ]
    c = choices(0.985, 0.495)
    ds = d.Directory(
        "source",
        "net",
        [dict(size=list(im.size), rgb=m.pages.identity(im))] * 2,
        f,
        c,
        d.masses(c),
    )
    law = choices(0.51)[0]
    return ds, d.Request(im, law, d.kernel.best_path(law)[0]), im


def test_exact_frame_path_loses_to_the_joint_measure():
    ds, req, _ = seeded()
    winners = ds.ask(req, methods=d.METHODS)
    assert winners["edit"].index == winners["fixed"].index == 0
    assert winners[d.PRIMARY].index == 1 and winners[d.PRIMARY].score > 0.999
    assert ds.ask(req, page=1, methods=d.METHODS) == winners
    missing = ds.ask(req, page=2, methods=d.METHODS)
    assert all(hit.index is None for hit in missing.values())
    for bad in [True, 0, -1, 3, "1"]:
        with pytest.raises(ValueError):
            ds.ask(req, page=bad)


def test_ordered_strip_reconstructed_at_output_and_original_verified():
    ds, req, im = seeded()
    selected = ds.ask(req)[d.PRIMARY]
    model = m.Reader().eval()
    r, files = d.deliver(ds, model, req, selected, "date", lambda i: im)
    read = Carrier.receive(lexicon(), files["answer.eqg"])
    hit = ds.fields[1]
    assert read.ink.cells == (
        Glyph.from_image(im.crop(hit.head)),
        Glyph.from_image(im.crop(hit.tag)),
    )
    assert read.corrections == 0
    assert (
        r["status"] == "ready"
        and r["stop"] == "complete"
        and len(r["output"]["tag"]["text"]) == 2
    )
    with Image.open(BytesIO(files["label.png"])) as a:
        assert a.tobytes() == im.crop(hit.tag).tobytes()
    with pytest.raises(ArithmeticError):
        d.deliver(
            ds, model, req, selected, "entry", lambda i: Image.new("RGB", im.size)
        )
    no_label, _, _ = seeded(True)
    r, files = d.deliver(no_label, model, req, selected, "date", lambda i: im)
    assert r["status"] == "no_label" and r["stop"] == "empty"
    assert "label.png" not in files and r["output"]["tag"] is None


def test_index_round_trip_and_verification(tmp_path):
    ds, q, _ = seeded()
    path = tmp_path / "idx"
    with path.open("wb") as out:
        ds.write(out)
    pin = m.pages.sha(path.read_bytes())
    recovered = d.Directory.load(path, pin, ds.pdf, ds.state)
    assert ds.ask(q, methods=d.METHODS) == recovered.ask(q, methods=d.METHODS)
    with pytest.raises(ValueError):
        d.Directory.load(path, pin, ds.pdf, "other")
    path.write_bytes(path.read_bytes() + b"different")
    with pytest.raises(ValueError):
        d.Directory.load(path, pin, ds.pdf, ds.state)


def test_tied_prefilter_visits_earlier_most_confident_indices():
    _, q, _ = seeded()
    fields = [
        m.Field(120 - i, (2, 2, 24, 14), None, 0.7 if i % 3 else 0.2, 0.1)
        for i in range(120)
    ]
    ids = np.arange(len(fields))
    order, sim = d.narrow(fields, [q.path] * len(ids), q, ids, False)
    assert len(order) == d.BUDGET and order[0] == 119 and all(i % 3 for i in order)
    assert min(sim) == 1


def test_blank_is_not_a_nonempty_reading():
    ds, q, im = seeded()
    x = q.law.copy()
    x[0] = x[1]
    q = d.Request(im, x, b"")
    for pick in ds.ask(q, methods=d.METHODS).values():
        assert pick.index is None
        assert set(d.deliver(ds, None, q, pick, "date", None).files) == {"question.png"}


def test_native_checkpoint_restore(tmp_path):
    from safetensors.torch import save

    net = m.Reader()
    buf = save(net.state_dict())
    path = tmp_path / "state"
    path.write_bytes(buf)
    key = m.pages.sha(buf)
    restored = d.restore(path, key)
    assert not restored.training and not any(
        p.requires_grad for p in restored.parameters()
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(net.parameters(), restored.parameters(), strict=True)
    )
    with pytest.raises(ValueError):
        d.restore(path, "unverified")
