"""Export a portable reader without a classifier row for each term."""

from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from safetensors.torch import save

from . import study as s, service as audit, train
from .study import c
from .service import app

PRODUCT = Path("models/glyph-stream/writing-phrases")


def no_rows(path):
    # Check the answer *vocabulary*, never ship questions, assignments, counts or keys.
    with np.load(path, allow_pickle=False) as words:
        assert set(words) == {
            "names",
            *(
                k + str(i)
                for i in (0, 1)
                for k in ("alphabet", "pictures", "phrases", "first")
            ),
        }
        ordered = words["names"].tolist()
        assert len(ordered) == 3847 and ordered == sorted(set(ordered))
        assert all(len(w) == 4 for w in ordered)
        for k in ("0", "1"):
            ids = words["phrases" + k]
            assert ids.shape == (3847, 4) and words["pictures" + k].shape == (
                8250,
                20,
                20,
            )
            assert (
                words["alphabet" + k].shape == (8250,)
                and (words["first" + k] == np.arange(len(ids))).all()
            )
            assert ["".join(r) for r in words["alphabet" + k][ids]] == ordered


def same(rows):
    return [
        {
            **r,
            "routes": {
                k: {a: b for a, b in v.items() if a != "seconds"}
                for k, v in r["routes"].items()
            },
        }
        for r in rows
    ]


def export(dest, pin):
    study, b = s.load("service", pin)
    fit, h = s.load("fit", c.sha(s.path("fit")))
    assert h.items() <= b.items()
    keys = study["model"]
    c.check(train.WEIGHTS, fit["weights"])
    book = c.check(s.FOLDER / "book.npz", keys["book"])
    no_rows(book)
    state = app.read_state(train.WEIGHTS, False)
    assert (
        not any(k.startswith("table.") for k in state)
        and app.checksum(state) == keys["retained"]
    )
    saved = dest / "writer.safetensors"
    terms = dest / "training/book.npz"
    files = {
        "writer.safetensors": c.install(saved, lambda f: f.write(save(state))),
        "training/book.npz": c.install(terms, lambda f: f.write(book.read_bytes())),
    }
    assert files["training/book.npz"] == keys["book"]
    # The public command defaults to this same verified receipt.
    restored = app.Reader.load(dest)
    assert restored.writer.table is None
    assert app.checksum(restored.writer.state_dict()) == keys["retained"]
    calls = [(r["question"], r["expected"], r["bank"]) for r in study["cases"]]
    with TemporaryDirectory(dir=s.W) as path:
        full = Path(path)
        observed = audit.sample(restored, calls, full)
        # The installation report adds the expected word's membership after sampling.
        with np.load(terms, allow_pickle=False) as inventory:
            vocabulary = set(inventory["names"].tolist())
        for entry in observed:
            label = entry["expected"]
            entry["expected_in_training"] = (
                label in vocabulary if len(label) == 4 else None
            )
        if same(observed) != same(study["cases"]):
            raise ValueError("Different emitted word")
        replayed = {
            str(p.relative_to(full)): c.sha(p) for p in full.rglob("*") if p.is_file()
        }
        if replayed != study["files"]:
            raise ValueError("Changed physical outputs")
    b.update(c.pins([s.D / "portable.py"]))
    c.verify(b)
    for p in (dest, terms.parent):
        p.chmod(0o755)
    for p in (saved, terms):
        p.chmod(0o644)
    return dict(
        files=files,
        bindings=b,
        atlas=keys["atlas"],
        vocabulary=3847,
        inventory=restored.writer.inventory(),
        signature=keys["retained"],
        examples=len(calls),
        routes=sum(len(a["routes"]) for a in observed),
        matched=len(replayed),
        state_bytes=saved.stat().st_size,
        vocabulary_bytes=terms.stat().st_size,
        atlas_bytes=(app.read_gap.ROOT / "atlas.npz").stat().st_size,
    )


def main(pin):
    t = c.start()
    os.umask(0o077)
    if os.getenv("CUDA_VISIBLE_DEVICES") or int(c.cost(t)["memory.max"]) > 12 << 30:
        raise RuntimeError("CPU only")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest = s.A / "portable.json"
    if PRODUCT.exists() or dest.exists():
        raise FileExistsError("Refuse to replace verified model")
    with TemporaryDirectory(dir=PRODUCT.parent) as box:
        out = Path(box) / "reader"
        details = export(out, pin)
        out.rename(PRODUCT)
    result = c.save(
        dest, dict(stage="portable", service=pin, cost=c.cost(t), **details)
    )
    dest.chmod(0o644)
    print(result, details["matched"], details["inventory"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
