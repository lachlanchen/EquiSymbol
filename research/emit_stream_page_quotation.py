"""Measure whole requests from the physical source. Never load answer labels."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

import numpy as np
import torch

from radial.stream_visual_quotation import Reader, ARMS, restore, blank_question, camera
from radial.stream_unlabelled_reader import Input
from radial.stream_selection_base import lexicon
from radial.stream_selection_input import INTERVAL
from research import emit_stream_attention_transfer as earlier
from research import train_stream_page_quotation as fit
from research.stream_legend import sha, write, read
from research.stream_exam_kit import save_rows, load_rows

SCRIPT = "research/emit_stream_page_quotation.py"
BATCH = earlier.first.BATCH
KEYS = (*ARMS, *(k + "-erased" for k in ARMS))
TABLE = {a + ".logits" for a in KEYS}
FILES = {"answers.jsonl.gz", "answers.zip"} | TABLE
FOLDER = fit.HERE / "outputs"
FREEZE = fit.PUBLIC / "freeze.json"
BOUND = (
    *earlier.CODE,
    SCRIPT,
    "radial/stream_selection_input.py",
    "radial/stream_image_pointer.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_reading_pixels.py",
)


def bind(pins):
    info = fit.verify(pins)
    return dict(
        fits=dict(zip(ARMS, pins, strict=True)),
        weights={k: v["weights"] for k, v in info.items()},
        protocol=fit.data.RULE,
        camera=fit.CAMERA_SHA,
        code={k: sha(k) for k in BOUND},
    )


def inputs():
    rows = earlier.inputs()
    assert len(rows) == 3078 and all(r["index"] == i and not r["title"] for i, r in enumerate(rows))
    assert sum(r["view"] == "mixed" for r in rows) == 1026
    return rows


def response(row):
    return dict(
        index=row["index"],
        view=row["view"],
        source=row["source"],
        question=row["question"],
        scores={},
        arms={},
    )


def store_logits(name, file, rows, logits):
    frame = logits.detach().cpu().numpy()
    assert len(frame) == len(rows)
    legal = 0
    for r, x in zip(rows, frame, strict=True):
        n, m = r["sizes"]
        y = x[n * INTERVAL : (n + m) * INTERVAL].astype("<f4", copy=False)
        assert np.isneginf(x[: n * INTERVAL]).all() and np.isneginf(x[(n + m) * INTERVAL :]).all()
        support = np.arange(m)[:, None] + np.arange(INTERVAL)[None] < m
        assert np.array_equal(np.isfinite(y).reshape(m, INTERVAL), support) and not np.isnan(y).any()
        data = y.tobytes()
        r["scores"][name] = earlier.cases.h(data)
        file.write(data)
        legal += int(support.sum())
    return legal


def erased(observations, ix):
    page = observations.page
    selected = page._replace(source=page.source[ix], layout=page.layout[ix], sizes=page.sizes[ix])
    return Input(blank_question(selected), observations.bank)


@torch.inference_mode()
def emit(pins, device, rows, root, joint, resolve):
    t = perf_counter()
    eye = camera(device=device)
    readers = {
        a: Reader(restore(a, p, device=device), eye, joint) for a, p in zip(ARMS, pins, strict=True)
    }
    torch.cuda.synchronize()
    timing = dict(restore=perf_counter() - t)
    vision = 0.0
    saved = set()
    totals = Counter()
    times = Counter()
    records = [response(r) for r in rows]
    assert all(r["index"] == i for i, r in enumerate(records))
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(root / "answers.zip", "x"))
        files = {a: stack.enter_context((root / (a + ".logits")).open("xb")) for a in KEYS}
        for i in range(0, len(rows), BATCH):
            group = rows[i : i + BATCH]
            exposed = [resolve(joint, x) for x in group]
            pages = [(q.strip_labels(), p.strip_labels()) for q, p in exposed]
            batch = records[i : i + BATCH]
            t0 = perf_counter()
            observations = readers["pages"].observe(pages)
            torch.cuda.synchronize()
            vision += perf_counter() - t0
            for r, (q, p) in zip(batch, pages, strict=True):
                r.update(sizes=[len(q), len(p)], q_pixels=q.fingerprint, p_pixels=p.fingerprint)
                totals["positions"] += len(q) + len(p)
            subset = [j for j, s in enumerate(group) if s["view"] == "mixed"]
            groups = [("", pages, batch, observations)]
            if subset:
                groups.append(
                    (
                        "-erased",
                        [pages[j] for j in subset],
                        [batch[j] for j in subset],
                        erased(observations, subset),
                    )
                )
            for suffix, pairs, where, features in groups:
                for a, reader in readers.items():
                    name = a + suffix
                    t0 = perf_counter()

                    def track(view, scores, name=name, features=features, where=where):
                        assert view is features
                        totals["legal"] += store_logits(name, files[name], where, scores)

                    replies = reader.choose(pairs, features, record=track)
                    torch.cuda.synchronize()
                    times[name] += perf_counter() - t0
                    for r, item in zip(where, replies, strict=True):
                        if item.next_score is None:
                            totals["runner_underflow"] += 1
                        item = replace(item, arm=name, next_score=item.next_score or 0.0)
                        earlier.first.persist(name, item, r, archive, saved, totals)
            if not i % 300:
                print(
                    i + len(group), "sources", round(vision, 1), round(perf_counter() - t, 1), flush=True
                )
    for r in records:
        wanted = KEYS if r["view"] == "mixed" else ARMS
        assert tuple(r["arms"]) == wanted and tuple(r["scores"]) == wanted
    assert all(totals[a] == len(rows) for a in ARMS)
    save_rows(root / "answers.jsonl.gz", records)
    assert {p.name for p in root.iterdir()} == FILES
    timing.update(sensor=vision, forward_and_score_archive=dict(times), wall=perf_counter() - t)
    return dict(
        batch=BATCH,
        requests=len(rows),
        distinct=len(saved),
        counts=dict(totals),
        timing=timing,
        files={name: sha(root / name) for name in sorted(FILES)},
        bytes={name: (root / name).stat().st_size for name in sorted(FILES)},
    )


def validate(pin, *, folder=FOLDER, release=FREEZE):
    if not __debug__ or not pin or sha(release) != pin:
        raise ValueError("Require external emission receipt")
    receipt = read(release)
    contracts = receipt["bindings"]
    assert contracts == bind([contracts["fits"][k] for k in ARMS])
    assert set(receipt["files"]) == FILES and {f.name for f in folder.iterdir()} == FILES
    assert all(sha(folder / k) == v for k, v in receipt["files"].items())
    rows = list(load_rows(folder / "answers.jsonl.gz", receipt["files"]["answers.jsonl.gz"]))
    assert len(rows) == receipt["requests"]
    for i, r in enumerate(rows):
        names = KEYS if r["view"] == "mixed" else ARMS
        assert r["index"] == i and set(r["arms"]) == set(r["scores"]) == set(names)
    return receipt, rows


def main(*pins):
    t = perf_counter()
    if FOLDER.exists() or FREEZE.exists():
        raise FileExistsError("Keep the original generation")
    fit.data.lens.numerical()
    torch.set_num_threads(1)
    bindings = bind(pins)
    examples = inputs()
    _, joint = lexicon()
    with fit.job(0.77) as run, TemporaryDirectory(dir=fit.HERE) as tmp:
        assert run.gpus == (0,)
        begin = fit.energy(run.gpus)
        root = Path(tmp)
        result = emit(pins, run.device, examples, root, joint, earlier.cases.case)
        result.update(
            bindings=bindings,
            surfaces=earlier.first.SURFACES,
            begin=begin,
            end=fit.energy(run.gpus),
            cost=fit.resource(t),
        )
        assert result["bindings"] == bind(pins) and result["cost"]["wall_seconds"] <= 5400
        root.rename(FOLDER)
        write(FREEZE, result)
        print(sha(FREEZE), result["counts"], result["timing"], result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
