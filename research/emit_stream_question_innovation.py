"""Compare the two question summaries with equal coverage of every long paragraph."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import numpy as np
import torch
from radial import stream_question_admission as reader, stream_scroll as geom
from radial.stream_scroll_reader import deliver
from radial.stream_folio import Folio
from radial.stream_visual_quotation import blank_question
from research import (
    train_stream_question_innovation as train,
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
ARMS = ("ridge", "scalar", "substitute", "more", "pages")
FILES = ("answers.gz", "logits.bin", "answers.zip")
JOB = "b9a2719e90ea4fc40e5ed7cee9411a47b37f194aa9c5cc010a7ddcf211eb4392"
PLAN = "4c68eaf9c8718568341a3c9448ef6d55e667bc5987ab3fe6a017bf72da55345c"
CODE = (
    *data.CODE,
    *train.CODE,
    "radial/stream_question_admission.py",
    "research/emit_stream_horizon.py",
    "research/emit_stream_glance.py",
    "research/emit_stream_question_innovation.py",
)


@torch.inference_mode(False)
def authenticate(scalar, ridge, more):
    if not __debug__ or sha(train.REG) != JOB or sha(PUBLIC / "evaluation.md") != PLAN:
        raise ValueError("Need registered experiment")
    meta = read(train.REG)
    assert meta == train.manifest(meta["compiled"])
    previous = base.source_checks()
    assert sha(data.mlqa.REPORT) == data.MLQA and sha(data.pages.RESULT) == data.XQUAD
    terms = dict(scalar=scalar, ridge=ridge, more=more)
    applied = {}
    for name, pin in terms.items():
        fresh = name != "more"
        target, root = (train if fresh else train.prev).paths(name)
        assert pin and sha(target) == pin
        fit = read(target)
        assert fit["registration"] == (JOB if fresh else train.FIXED)
        assert fit["arm"] == name and fit["steps"] == fit["total"] == meta["total"]["steps"]
        assert fit["file"] == str(root / "weights.safetensors") and sha(fit["file"]) == fit["weights"]
        assert fit["parameters"] == meta["parameters" if fresh else "endpoint"]
        assert sha(root / "history.json") == fit["progress"]
        assert sha(root / "cursor.json") == fit["recovery"]
        cursor = read(root / "cursor.json")
        assert sha(root / cursor["file"]) == cursor["checkpoint"] == fit["checkpoint"]
        assert cursor["tensors"] == fit["final"] != fit["initial"]
        if fresh:
            assert fit["projection"] == meta["projection"] and fit["served"] == fit["parameters"]
        applied[name] = fit
    assert applied["scalar"]["origin"] == applied["ridge"]["origin"]
    for key in ("initial", "ancestor"):
        assert len({r[key] for r in applied.values()}) == 1
    return dict(
        training=JOB,
        plan=PLAN,
        xquad=data.XQUAD,
        mlqa=data.MLQA,
        base=previous,
        pins=terms,
        states={a: x["weights"] for a, x in applied.items()},
        code={k: sha(k) for k in CODE},
    )


def readers(bindings, device):
    pins = bindings["pins"]
    models = {m: reader.load(m, pins[m], device=device) for m in train.ARMS}
    models.update(
        substitute=reader.load("ridge", pins["ridge"], approximation=True, device=device),
        more=data.control.load("more", pins["more"], device=device),
        pages=base.whole.load(base.PAGES, device=device),
    )
    assert models["pages"].joint is None
    return models


def bands(net, view, q, coords, erase):
    page = blank_question(view.page) if erase else view.page
    out = net.layer(page, view.bank)
    scores = out.reshape(len(coords), -1, geom.WIDTH)[:, q:].contiguous().cpu().numpy()
    return [x[: b - a] for x, (a, b) in zip(scores, coords, strict=True)]


def select(blocks, q, p):
    if len(blocks) == 1:
        geom.check(blocks[0], len(p))
        win = geom.best(blocks[0])
    else:
        win = geom.combine(q, len(p), blocks, ("aligned",))[0]["aligned"]
    return deliver(p.cells, win)


def store(file, coords, blocks):
    results = []
    for (i, j), x in zip(coords, blocks, strict=True):
        assert x.shape == (j - i, geom.WIDTH) and x.dtype == np.float32
        geom.check(x, j - i)
        data = x.astype("<f4", copy=False).tobytes()
        results.append(
            dict(start=i, n=j - i, offset=file.tell(), bytes=len(data), sha=sha256(data).hexdigest())
        )
        file.write(data)
    return results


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
            low = nets["ridge"].observe(pairs)
            full = nets["pages"].observe(pairs)
            base.equal_source(low, full)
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
                        full if name == "pages" else low,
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
        raise ValueError("Require the original two-arm freeze")
    sealed = read(FREEZE)
    assert sealed["bindings"] == authenticate(**sealed["bindings"]["pins"])
    assert {k: sha(DEST / k) for k in FILES} == sealed["files"]
    rows = list(load_rows(DEST / "answers.gz", sealed["files"]["answers.gz"]))
    assert sealed["rows"] == len(rows) == 2 * data.N
    assert sealed["answers"] == len(ARMS) * len(rows)
    return sealed, rows


@torch.inference_mode()
def main(scalar, ridge, more):
    if FREEZE.exists() or DEST.exists():
        raise ValueError("Keep earlier outputs")
    torch.set_num_threads(1)
    base.previous.fit.data.lens.numerical()
    start = perf_counter()
    with train.job(0.64) as owner, TemporaryDirectory(dir=PRIVATE) as tmp:
        assert owner.world == 1
        entry = train.energy(owner.gpus)
        bindings = authenticate(scalar, ridge, more)
        folder = Path(tmp)
        report = collect(folder, readers(bindings, owner.device), data.sources())
        assert report["languages"] == {
            "mlqa-en": 374,
            "mlqa-zh": 529,
            "xquad-en": 1190,
            "xquad-zh": 1190,
        }
        assert bindings == authenticate(scalar, ridge, more)
        report.update(
            bindings=bindings, energy_mJ=[entry, train.energy(owner.gpus)], cost=train.guard(start, 5400)
        )
        folder.rename(DEST)
        write(FREEZE, report)
        print("closed", sha(FREEZE), report["answers"], report["scores"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
