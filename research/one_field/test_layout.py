"""Training input and resource invariants without any real images."""

from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
from . import pictures as p, layout as rules


def test_reads_single_doc_after_exclusions(monkeypatch):
    items = [
        ("A", "old", b"xyz", "x"),
        ("B", "seen", b"s", "y"),
        ("C", "seen", b"t", "w"),
        ("D", "new", b"s", "y"),
        ("E", "last", b"t", "z"),
    ]
    monkeypatch.setattr(p, "N", 2)
    monkeypatch.setattr(p.docs, "training", lambda: iter(items))
    monkeypatch.setattr(p.docs, "check", lambda *a: None)
    monkeypatch.setattr(p.docs, "held", lambda _: {"old"})
    monkeypatch.setattr(
        p.docs, "order", lambda: iter(dict(page=x, document=y, encoded=z) for x, y, _, z in items)
    )
    assert [r["source"] for r, _ in p.documents("test")] == [1, 4]


def test_interleaving_print_and_recovery(monkeypatch):
    monkeypatch.setattr(p, "N", 8)
    monkeypatch.setattr(p.corpus, "verified", lambda x: {"private": {p.corpus.ROWS.name: "sha"}})
    data = [
        dict(passage=p, corpus=k)
        for k in ("SQuAD", "CMRC")
        for p in [k + x for x in ("1", "1", "!", "2", "3", "4")]
    ]
    monkeypatch.setattr(p, "load_rows", lambda *a: iter(data))
    monkeypatch.setattr(
        p.types,
        "printer",
        lambda language, view: SimpleNamespace(
            supports=lambda x: "!" not in x, print=lambda x: (Image.new("L", (6, 9), 255),)
        ),
    )
    result = list(p.printed("sha"))
    assert [z[0]["source"] for z in result] == [0, 3, 4, 5, 6, 9, 10, 11]
    assert [(r["face"], r["codec"]) for r, _ in result] == [
        ("sans", "clean"),
        ("serif", "clean"),
        ("sans", "jpeg"),
        ("serif", "jpeg"),
    ] * 2
    b = BytesIO()
    Image.new("L", (4, 6), 0).save(b, format="PNG")
    raw = b.getvalue()
    rows = [(dict(kind="scan", image=sha256(raw).hexdigest()), raw)] * 8
    ink, manifest = p.pack((result, rows))
    assert ink[:8].max() == 0 and ink[8:].min() == 255 and len(manifest) == 16


def test_augmentation_and_loss():
    x = torch.linspace(0, 1, 96**2).reshape(1, 1, 96, 96).repeat(15, 1, 1, 1)

    def gen():
        return torch.Generator().manual_seed(603170)

    y = rules.perturb(x, gen())
    assert torch.equal(y, rules.perturb(x, gen())) and not torch.equal(y[0], y[1])
    assert 0 <= y.min() and 1 >= y.max()
    net = rules.Layout()
    sig = rules.signature(net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    item = rules.epoch(
        net, opt, x, torch.arange(15).remainder(2).float(), np.random.default_rng(9), gen()
    )
    assert item["mean"] > 0 and item["batches"] == 1 and sig != rules.signature(net)
