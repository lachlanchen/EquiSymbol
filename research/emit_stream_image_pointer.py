"""Collect all five interval decisions before using any answer references."""

from __future__ import annotations
from base64 import b64encode
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import gc
import sys

import numpy as np
import torch

from radial.stream_passage_pointer import Reader
from radial.stream_image_pointer import INTERVAL
from research import replay_stream_pointer_law as replay
from research import cases_stream_visual_selection as cases
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows

lens = replay.fit.lens
OUT = lens.data.OUT
HERE = lens.data.HERE
ROOT = HERE / "outputs"
CLOSURE = OUT / "freeze.json"
SURFACES = "9cd267c9dab52712a17c23bb10005376965166cc919bf637c5d34814328862e6"
PIN = [
    "research/emit_stream_image_pointer.py",
    "research/replay_stream_pointer_law.py",
    "research/cases_stream_visual_selection.py",
    "research/stream_exam_kit.py",
    "radial/stream_passage_pointer.py",
    "radial/stream_visual_answer.py",
    "radial/stream_optical_words.py",
    "radial/stream_selection_base.py",
    "radial/stream_edges.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "radial/stream_factor_code.py",
]
BATCH = 12


def variants(name):
    return (name,) if name == "image" else (name, name + "-suppressed")


ARMS = tuple(k for arm in replay.fit.NAMES for k in variants(arm))
FILES = {"answers.zip", "answers.jsonl.gz"} | {f"{a}.logits" for a in ARMS} | {"native.u8", "partner.u8"}


def releases(proof):
    cards = replay.checked(proof)
    assert all(c["evidence"][:2] == cards["image"]["evidence"][:2] for c in cards.values())
    rows = cases.paragraphs(SURFACES)
    assert len(rows) == 3078 and all(x["index"] == i and not x["title"] for i, x in enumerate(rows))
    return dict(
        proof=proof,
        surfaces=SURFACES,
        models=read(replay.OUT)["fits"],
        code={p: sha(p) for p in PIN},
        weights={k: v["weights"] for k, v in cards.items()},
    ), rows


def observed(arm, feats, score, omitted, group, storage, files):
    """Save all real document scores. Layout is start then length, excluding question."""
    method = arm + ("-suppressed" if omitted else "")
    scores = score.float().cpu().numpy()
    for j, r in enumerate(group):
        index = r["index"]
        q, p = feats.reading[j]
        left, right = len(q), len(p) + len(q)
        assert left > 0 and len(p) > 0 and right == r["cells"]
        report = storage[index]
        view = dict(words=[q, p], layout=cases.h(feats.page.layout[j, :right].cpu().numpy().tobytes()))
        if arm == "image":
            assert not omitted and "words" not in report
            report.update(view)
        else:
            assert all(report[k] == v for k, v in view.items())
        if not omitted:
            a = feats.windows[j]
            detail = dict(windows=a, missing=j in feats.missing)
            if arm != "image":
                assert (a == 0) == detail["missing"]
                weights = feats.page.attention[j, :right].cpu().numpy().tobytes()
                detail["attention"] = cases.h(weights)
                files[arm + ".u8"].write(weights)
            report["observations"][arm] = detail
        line = scores[j, left * INTERVAL : right * INTERVAL].astype("<f4", copy=False)
        assert not np.isnan(line).any() and int(np.isfinite(line).sum()) == sum(
            min(INTERVAL, i + 1) for i in range(len(p))
        )
        blob = line.tobytes()
        report["scores"][method] = cases.h(blob)
        files[method + ".logits"].write(blob)


def persist(method, answer, report, zipfile, recorded, count):
    info = None
    if answer is not None:
        assert method == answer.arm and answer.next_score is not None
        info = dict(**answer.receipt(), code=b64encode(answer.edges).decode("ascii"))
        key = info["surface"]
        if key not in recorded:
            zipfile.writestr(ZipInfo(key + ".eqg"), answer.packet)
            recorded.add(key)
        count[method] += 1
        count["returned_glyphs"] += len(answer.visual)
        count["anonymous"] += len(info["anonymous"])
    else:
        count[method + "_missing"] += 1
    report["arms"][method] = info


@torch.inference_mode()
def emit(arm, pin, device, rows, storage, files, archive, recorded):
    t0 = perf_counter()
    reader = Reader.load(arm, pin, device=device)
    torch.cuda.synchronize()
    cost = dict(restore=perf_counter() - t0)
    count = Counter()
    seconds = 0.0
    for i in range(0, len(rows), BATCH):
        group = rows[i : i + BATCH]
        pairs = [cases.case(reader.joint, x) for x in group]

        def capture(features, z, omit):
            observed(arm, features, z, omit, group, storage, files)

        t = perf_counter()
        result = reader.predict(pairs, suppress=arm != "image", observe=capture, verify=True)
        torch.cuda.synchronize()
        seconds += perf_counter() - t
        assert tuple(result) == variants(arm)
        for method, answers in result.items():
            for row, answer in zip(group, answers, strict=True):
                persist(method, answer, storage[row["index"]], archive, recorded, count)
        if not i % (BATCH * 25):
            print(
                "read",
                arm,
                i + len(group),
                dict(count),
                round(seconds, 2),
                round(perf_counter() - t0, 2),
                flush=True,
            )
    assert all(count[k] + count[k + "_missing"] == len(rows) for k in variants(arm))
    cost.update(
        including_diagnostics=seconds,
        wall=perf_counter() - t0,
        allocated=torch.cuda.max_memory_allocated(),
        peak_scope="cumulative maximum including prior arms",
    )
    return dict(counts=dict(count), cost=cost)


def verify(pin):
    if not pin or sha(CLOSURE) != pin:
        raise ValueError("Seal all interval decisions before evaluation")
    card = read(CLOSURE)
    record, rows = releases(card["bindings"]["proof"])
    assert record == card["bindings"] and set(card["files"]) == FILES
    for path, h in card["files"].items():
        assert sha(ROOT / path) == h
    responses = list(load_rows(ROOT / "answers.jsonl.gz", card["files"]["answers.jsonl.gz"]))
    for row, answer in zip(rows, responses, strict=True):
        assert all(row[k] == answer[k] for k in ("index", "source", "question"))
        assert set(answer["arms"]) == set(answer["scores"]) == set(ARMS)
        assert set(answer["observations"]) == set(replay.fit.NAMES)
        assert sum(map(len, answer["words"])) == row["cells"]
    return rows, responses


def main(proof):
    if ROOT.exists() or CLOSURE.exists() or not __debug__:
        raise FileExistsError("Retain the first emission")
    start = perf_counter()
    lens.numerical()
    torch.set_num_threads(1)
    bound, rows = releases(proof)
    storage = [
        dict(
            index=r["index"],
            question=r["question"],
            source=r["source"],
            arms={},
            observations={},
            scores={},
        )
        for r in rows
    ]
    stats = {}
    recorded = set()
    with lens.job(0.8) as run, TemporaryDirectory(dir=HERE) as path:
        dest = Path(path)
        power = lens.energy(run.gpus)
        with ExitStack() as stack:
            archive = stack.enter_context(ZipFile(dest / "answers.zip", "x"))
            files = {
                name: stack.enter_context((dest / name).open("xb"))
                for name in sorted(FILES)
                if name.endswith((".logits", ".u8"))
            }
            for arm, pin in bound["models"].items():
                stats[arm] = emit(arm, pin, run.device, rows, storage, files, archive, recorded)
                lens.limits(start, run)
                gc.collect()
                torch.cuda.empty_cache()
        end = lens.energy(run.gpus)
        save_rows(dest / "answers.jsonl.gz", storage)
        assert set(p.name for p in dest.iterdir()) == FILES
        assert all(tuple(r["arms"]) == ARMS for r in storage)
        assert releases(proof)[0] == bound
        summary = dict(
            bindings=bound,
            models=stats,
            distinct=len(recorded),
            requests=len(rows),
            batch=BATCH,
            files={p: sha(dest / p) for p in sorted(FILES)},
            bytes={p: (dest / p).stat().st_size for p in sorted(FILES)},
            energy_before=power,
            energy_after=end,
            cost=lens.limits(start, run),
        )
        dest.rename(ROOT)
    write(CLOSURE, summary)
    print("closed", sha(CLOSURE), len(rows), len(recorded), summary["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
