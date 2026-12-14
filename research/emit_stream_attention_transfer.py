"""Collect answers from images with every character annotation removed."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import torch
import numpy as np

from radial.stream_unlabelled_reader import Reader, restore, camera, CAMERA, CAMERA_SHA
from radial.stream_attention_transfer import ARMS
from radial.stream_selection_base import lexicon
from research import train_stream_attention_transfer as fit
from research import emit_stream_image_pointer as first
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

lens = fit.lens
cases = first.cases
PUBLIC = fit.HERE
HERE = fit.ROOT
ROOT = HERE / "outputs"
CLOSURE = PUBLIC / "freeze.json"
PARENT = "12f16492706c1bd4374ae173118a6bd8caa154b4e2f28db0cc4e662b594a8a7e"
CODE = [
    *first.PIN,
    "research/emit_stream_attention_transfer.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_attention_transfer.py",
    "radial/stream_typebank.py",
    "radial/stream_edges.py",
]
FILES = {"answers.zip", "answers.jsonl.gz", "positions.u8"} | {f"{a}.logits" for a in ARMS}


def bind(pins):
    releases = dict(zip(ARMS, pins, strict=True))
    cards = fit.complete(pins)
    assert sha(CAMERA) == CAMERA_SHA
    assert sha(first.CLOSURE) == PARENT
    reference = read(first.CLOSURE)
    assert reference["batch"] == first.BATCH and reference["bindings"]["surfaces"] == first.SURFACES
    return dict(
        fits=releases,
        images=first.SURFACES,
        prior=PARENT,
        camera=CAMERA_SHA,
        weights={x["arm"]: x["weights"] for x in cards.values()},
        source={p: sha(p) for p in CODE},
    )


def inputs():
    rows = cases.paragraphs(first.SURFACES)
    assert len(rows) == 3078 and all(v["index"] == i and not v["title"] for i, v in enumerate(rows))
    return rows


@torch.inference_mode()
def emit(pins, device, rows, storage, files, archive):
    t = perf_counter()
    _, joint = lexicon()
    eye = camera(device=device)
    pool = {
        arm: Reader(restore(arm, pin, device=device), eye, joint)
        for arm, pin in zip(ARMS, pins, strict=True)
    }
    torch.cuda.synchronize()
    cost = dict(restore=perf_counter() - t)
    count = Counter()
    recorded = set()
    sight = 0
    times = Counter()
    for i in range(0, len(rows), first.BATCH):
        group = rows[i : i + first.BATCH]
        inputs = [cases.case(joint, x) for x in group]
        naked = [(q.strip_labels(), p.strip_labels()) for q, p in inputs]
        start = perf_counter()
        features = pool["alone"].observe(naked)
        torch.cuda.synchronize()
        sight += perf_counter() - start
        assert features.page.attention is None
        for j, (row, (q, p)) in enumerate(zip(group, naked, strict=True)):
            assert len(q) + len(p) == row["cells"]
            n = row["cells"]
            z = features.page.layout[j, :n].cpu().numpy().tobytes()
            assert len(z) == 18 * n
            count["positions"] += n
            storage[row["index"]].update(sizes=[len(q), len(p)], layout=cases.h(z))
            files["positions.u8"].write(z)
        for arm, reader in pool.items():
            start = perf_counter()

            def persist(view, scores):
                assert view is features
                raw = scores.cpu().numpy()
                for j, row in enumerate(group):
                    n, m = storage[row["index"]]["sizes"]
                    x = raw[j, n * first.INTERVAL : (n + m) * first.INTERVAL].astype("<f4", copy=False)
                    assert not np.isnan(x).any()
                    assert np.isfinite(x).sum() == sum(min(first.INTERVAL, k + 1) for k in range(m))
                    blob = x.tobytes()
                    storage[row["index"]]["scores"][arm] = cases.h(blob)
                    files[arm + ".logits"].write(blob)

            replies = reader.choose(naked, features, record=persist)
            torch.cuda.synchronize()
            times[arm] += perf_counter() - start
            for r, answer in zip(group, replies, strict=True):
                first.persist(arm, answer, storage[r["index"]], archive, recorded, count)
        if i % 300 == 0:
            print(
                "glyphs",
                i + len(group),
                count["positions"],
                round(sight, 2),
                round(perf_counter() - t, 2),
                flush=True,
            )
    assert all(count[k] == len(rows) for k in ARMS)
    cost.update(measure=sight, per_arm_including_logit_export=dict(times), wall=perf_counter() - t)
    return dict(distinct=len(recorded), counts=dict(count), timing=cost)


def verify(pin):
    if not pin or sha(CLOSURE) != pin:
        raise ValueError("Expected signed outcomes")
    card = read(CLOSURE)
    assert card["bindings"] == bind([card["bindings"]["fits"][k] for k in ARMS])
    assert set(card["files"]) == FILES
    for f, h in card["files"].items():
        assert sha(ROOT / f) == h
    rows = inputs()
    replies = list(load_rows(ROOT / "answers.jsonl.gz", card["files"]["answers.jsonl.gz"]))
    for r, a in zip(rows, replies, strict=True):
        assert all(r[k] == a[k] for k in ("index", "question", "source"))
        assert set(a["arms"]) == set(a["scores"]) == set(ARMS)
        assert sum(a["sizes"]) == r["cells"]
    return rows, replies


def main(*pins):
    if ROOT.exists() or CLOSURE.exists() or not __debug__:
        raise FileExistsError("Use a fresh release")
    start = perf_counter()
    lens.numerical()
    torch.set_num_threads(1)
    bound = bind(pins)
    rows = inputs()
    storage = [
        dict(index=r["index"], source=r["source"], question=r["question"], scores={}, arms={})
        for r in rows
    ]
    with lens.job(0.8) as run, TemporaryDirectory(dir=HERE) as path:
        dest = Path(path)
        energy = lens.energy(run.gpus)
        with ExitStack() as stack:
            archive = stack.enter_context(ZipFile(dest / "answers.zip", "x"))
            files = {
                name: stack.enter_context((dest / name).open("xb"))
                for name in sorted(FILES)
                if name.endswith((".u8", ".logits"))
            }
            summary = emit(pins, run.device, rows, storage, files, archive)
        end = lens.energy(run.gpus)
        save_rows(dest / "answers.jsonl.gz", storage)
        assert set(p.name for p in dest.iterdir()) == FILES
        assert all(tuple(r["arms"]) == ARMS and set(r["scores"]) == set(ARMS) for r in storage)
        assert bind(pins) == bound
        summary.update(
            bindings=bound,
            requests=len(rows),
            batch=first.BATCH,
            files={p: sha(dest / p) for p in sorted(FILES)},
            bytes={p: (dest / p).stat().st_size for p in sorted(FILES)},
            energy_before=energy,
            energy_after=end,
            cost=lens.limits(start, run),
        )
        dest.rename(ROOT)
    write(CLOSURE, summary)
    print("frozen", sha(CLOSURE), summary["counts"], summary["timing"], summary["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
