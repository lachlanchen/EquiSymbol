"""Emit the two learned chain readers and the matched order-removal diagnostic."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import torch
from radial import stream_anchor_reader as reader, stream_scroll as geom
from radial.stream_folio import Folio
from research import (
    train_stream_anchors as train,
    emit_stream_question_innovation as original,
    emit_stream_glance as base,
    emit_stream_horizon as data,
    emit_stream_scroll as views,
)
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows

PUBLIC = train.PUBLIC
PRIVATE = train.PRIVATE
FREEZE = PUBLIC / "freeze.json"
DEST = PRIVATE / "replies"
ARMS = ("ordered", "unrestricted", "relaxed")
ALL = (*ARMS, "more", "pages")
FILES = original.FILES
JOB = "cc34e7a02278347211d673dcd8a33fdc863102884417b6e51d9e74c725388da7"
PLAN = "6a33155257695eb16d0829558bad0a85da37309cbf5eece579b19f344369df77"
CODE = (*original.CODE, *train.CODE, "radial/stream_anchor_reader.py", "research/emit_stream_anchors.py")


@torch.inference_mode(False)
def authenticate(unrestricted, ordered):
    if not __debug__ or sha(train.REG) != JOB or sha(PUBLIC / "evaluation.md") != PLAN:
        raise ValueError("Registered anchors required")
    meta = read(train.REG)
    assert meta == train.manifest(meta["compiled"])
    previous = base.source_checks()
    assert sha(data.mlqa.REPORT) == data.MLQA and sha(data.pages.RESULT) == data.XQUAD
    terms = dict(unrestricted=unrestricted, ordered=ordered)
    assert tuple(terms) == train.ARMS
    applied = {}
    for k, v in terms.items():
        target, root = train.paths(k)
        assert v and sha(target) == v
        fit = read(target)
        assert (
            fit["registration"] == JOB
            and fit["arm"] == k
            and fit["steps"] == fit["total"] == meta["total"]["steps"]
        )
        assert fit["parameters"] == meta["parameters"] == fit["served"]
        assert fit["file"] == str(root / "weights.safetensors") and sha(fit["file"]) == fit["weights"]
        assert fit["projection"] == meta["projection"]
        assert (
            sha(root / "history.json") == fit["progress"]
            and sha(root / "cursor.json") == fit["recovery"]
        )
        c = read(root / "cursor.json")
        assert (
            sha(root / c["file"]) == c["checkpoint"] == fit["checkpoint"]
            and c["tensors"] == fit["final"] != fit["origin"]
        )
        applied[k] = fit
    assert all(
        applied["unrestricted"][t] == applied["ordered"][t]
        for t in ("initial", "ancestor", "origin", "projection")
    )
    assert applied["unrestricted"]["weights"] != applied["ordered"]["weights"]
    return dict(
        training=JOB,
        plan=PLAN,
        xquad=data.XQUAD,
        mlqa=data.MLQA,
        base=previous,
        pins=terms,
        states={k: r["weights"] for k, r in applied.items()},
        code={k: sha(k) for k in CODE},
    )


def readers(bindings, device):
    pins = bindings["pins"]
    models = {k: reader.load(k, pins[k], device=device) for k in train.ARMS}
    models["relaxed"] = reader.load("ordered", pins["ordered"], unrestricted=True, device=device)
    return models


bands = original.bands
store = original.store
select = original.select


def collect(folder, nets, stream, n=data.N, noisy=True):
    rows = []
    seen = set()
    legal = 0
    start = perf_counter()
    with (folder / "logits.bin").open("xb") as f, ZipFile(
        folder / "answers.zip", "x", compression=ZIP_DEFLATED
    ) as z:
        for collection, lang, idx, q, p in stream:
            coords = geom.windows(len(q), len(p))
            assert 0 < len(coords) <= 8 and q == q.strip_labels() and p == p.strip_labels()
            pairs = [(q, Folio(p.cells[a:b])) for a, b in coords]
            low = nets["ordered"].observe(pairs)
            input_ = dict(
                collection=collection,
                lang=lang,
                index=idx,
                question=q.fingerprint,
                page=p.fingerprint,
                sizes=[len(q), len(p)],
            )
            for condition in data.CONDITIONS:
                out = {}
                for name in ARMS:
                    blocks = bands(
                        nets[name],
                        low,
                        len(q),
                        coords,
                        condition == "erased",
                    )
                    result = views.answer(select(blocks, len(q), p), p.cells, z, seen)
                    result.update(logits=store(f, coords, blocks))
                    out[name] = result
                legal += sum(geom.legal(b - a) for a, b in coords) * len(out)
                rows.append(dict(**input_, condition=condition, arms=out))
            if noisy and not len(rows) % 512:
                print("closed", len(rows), round(perf_counter() - start, 2), flush=True)
    save_rows(folder / "answers.gz", rows)
    assert len(rows) == 2 * n and len({(v["collection"], v["lang"], v["index"]) for v in rows}) == n
    return dict(
        rows=len(rows),
        answers=len(rows) * len(ARMS),
        unique=len(seen),
        scores=legal,
        languages=dict(Counter(v["collection"] + "-" + v["lang"] for v in rows[::2])),
        code_bytes=(folder / "logits.bin").stat().st_size,
        seconds=perf_counter() - start,
        files={name: sha(folder / name) for name in FILES},
    )


def sealed(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Require the original anchor freeze")
    sealed = read(FREEZE)
    assert sealed["bindings"] == authenticate(**sealed["bindings"]["pins"])
    assert {k: sha(DEST / k) for k in FILES} == sealed["files"]
    rows = list(load_rows(DEST / "answers.gz", sealed["files"]["answers.gz"]))
    assert sealed["rows"] == len(rows) == 2 * data.N
    assert sealed["answers"] == len(ARMS) * len(rows)
    return sealed, rows


@torch.inference_mode()
def main(unrestricted, ordered):
    if FREEZE.exists() or DEST.exists():
        raise ValueError("Keep earlier outputs")
    torch.set_num_threads(1)
    base.previous.fit.data.lens.numerical()
    start = perf_counter()
    with train.job(0.64) as owner, TemporaryDirectory(dir=PRIVATE) as tmp:
        assert owner.world == 1
        entry = train.energy(owner.gpus)
        bindings = authenticate(unrestricted, ordered)
        folder = Path(tmp)
        report = collect(folder, readers(bindings, owner.device), data.sources())
        assert report["languages"] == {
            "mlqa-en": 374,
            "mlqa-zh": 529,
            "xquad-en": 1190,
            "xquad-zh": 1190,
        }
        assert bindings == authenticate(unrestricted, ordered)
        report.update(
            bindings=bindings, energy_mJ=[entry, train.energy(owner.gpus)], cost=train.guard(start, 5400)
        )
        folder.rename(DEST)
        write(FREEZE, report)
        print("closed", sha(FREEZE), report["answers"], report["scores"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
