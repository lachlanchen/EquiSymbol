"""Seal native quotations with and without the two new observations."""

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

from radial.stream_state_reader import Reader, restore, ARMS as FITS, ABLATIONS
from radial.stream_glyph_states import HEADS, TOTAL
from research import train_stream_state_pointer as fit
from research import emit_stream_image_pointer as first
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

lens = fit.lens
cases = first.cases
PUBLIC = fit.obs.PUBLIC
HERE = fit.obs.LOCAL
ROOT = HERE / "outputs"
CLOSURE = PUBLIC / "freeze.json"
PARENT = "12f16492706c1bd4374ae173118a6bd8caa154b4e2f28db0cc4e662b594a8a7e"
CODE = [*first.PIN, "research/emit_stream_state_pointer.py", "radial/stream_state_reader.py"]
ARMS = (*FITS, *("combined-no-" + x for x in ABLATIONS))
FILES = {"answers.zip", "answers.jsonl.gz", "observations.u8"} | {f"{a}.logits" for a in ARMS}


def bind(pins):
    releases = dict(zip(FITS, pins, strict=True))
    cards = [fit.checked(arm, pin) for arm, pin in releases.items()]
    assert len(set(x["observations"] for x in cards)) == 1
    assert sha(first.CLOSURE) == PARENT
    reference = read(first.CLOSURE)
    assert reference["batch"] == first.BATCH and reference["bindings"]["surfaces"] == first.SURFACES
    assert reference["bindings"]["models"]["native"] == fit.obs.PARENT
    assert reference["files"]["native.u8"] == sha(first.ROOT / "native.u8")
    return dict(
        fits=releases,
        images=first.SURFACES,
        prior=PARENT,
        observations=cards[0]["observations"],
        weights={x["arm"]: x["weights"] for x in cards},
        source={p: sha(p) for p in CODE},
    )


def inputs():
    rows = cases.paragraphs(first.SURFACES)
    assert len(rows) == 3078 and all(v["index"] == i and not v["title"] for i, v in enumerate(rows))
    return rows


def observation(features, group, storage, files, reference, counts):
    for j, row in enumerate(group):
        index = row["index"]
        n = row["cells"]
        q, p = features.reading[j]
        assert len(q) > 0 and len(p) > 0 and len(q) + len(p) == n
        actual = features.page.attention[j, :n].cpu().numpy()
        previous = reference.read(n * HEADS)
        assert len(previous) == n * HEADS
        heads = actual[:, :HEADS].tobytes()
        if previous != heads:
            counts["attention_queries_changed"] += 1
            counts["attention_changes"] += sum(x != y for x, y in zip(previous, heads, strict=True))
        counts["attention_compared"] += len(previous)
        counts["positions"] += n
        blob = actual.tobytes()
        assert len(blob) == n * TOTAL
        files["observations.u8"].write(blob)
        count = features.windows[j]
        missing = j in features.missing
        assert (count == 0) == missing
        counts["windows"] += count
        counts["missing"] += int(missing)
        entry = storage[index]
        entry.update(
            words=[q, p],
            layout=cases.h(features.page.layout[j, :n].cpu().numpy().tobytes()),
            evidence=dict(
                windows=count, missing=missing, measurements=cases.h(blob), attention=cases.h(heads)
            ),
        )


@torch.inference_mode()
def emit(pins, device, rows, storage, files, archive, reference):
    t = perf_counter()
    reader = Reader.load("context", pins[0], device=device)
    readers = {"context": reader}
    for arm, pin in zip(FITS[1:], pins[1:], strict=True):
        net = readers[arm] = Reader(
            reader.joint, reader.eye, restore(arm, pin, device), reader.net, reader.alphabet
        )
        net.lock = reader.lock
    torch.cuda.synchronize()
    cost = dict(restore=perf_counter() - t)
    count = Counter()
    recorded = set()
    attention = 0
    times = Counter()
    for i in range(0, len(rows), first.BATCH):
        group = rows[i : i + first.BATCH]
        pairs = [cases.case(reader.joint, row) for row in group]
        start = perf_counter()
        signals = reader.observe(pairs, verify=True)
        torch.cuda.synchronize()
        attention += perf_counter() - start
        observation(signals, group, storage, files, reference, count)

        def save(method, features, scores):
            # Only logits here. All five methods use the same recorded observation.
            values = scores.float().cpu().numpy()
            width = first.INTERVAL
            for j, row in enumerate(group):
                record = storage[row["index"]]
                q, p = features.reading[j]
                line = values[j, len(q) * width : (len(q) + len(p)) * width].astype("<f4", copy=False)
                assert not np.isnan(line).any()
                assert int(np.isfinite(line).sum()) == sum(min(k + 1, width) for k in range(len(p)))
                blob = line.tobytes()
                record["scores"][method] = cases.h(blob)
                files[method + ".logits"].write(blob)

        for arm, model in readers.items():
            for drop in [(), *((a,) for a in ABLATIONS)] if arm == "combined" else [()]:
                method = arm + ("-no-" + drop[0] if drop else "")
                start = perf_counter()
                replies = model.decide(pairs, signals, omit=drop, observe=save)
                torch.cuda.synchronize()
                times[method] += perf_counter() - start
                for row, reply in zip(group, replies, strict=True):
                    first.persist(method, reply, storage[row["index"]], archive, recorded, count)
        if i % (first.BATCH * 25) == 0:
            print(
                "images",
                i + len(group),
                count["positions"],
                round(attention, 2),
                round(perf_counter() - t, 2),
                flush=True,
            )
    assert not reference.read(1)
    assert all(count[k] + count[k + "_missing"] == len(rows) for k in ARMS)
    cost.update(measure=attention, per_arm_including_logit_export=dict(times), wall=perf_counter() - t)
    return dict(distinct=len(recorded), counts=dict(count), timing=cost)


def verify(pin):
    if not pin or sha(CLOSURE) != pin:
        raise ValueError("Expected signed outcomes")
    card = read(CLOSURE)
    assert card["bindings"] == bind([card["bindings"]["fits"][k] for k in FITS])
    assert set(card["files"]) == FILES
    for f, h in card["files"].items():
        assert sha(ROOT / f) == h
    rows = inputs()
    replies = list(load_rows(ROOT / "answers.jsonl.gz", card["files"]["answers.jsonl.gz"]))
    for r, a in zip(rows, replies, strict=True):
        assert all(r[k] == a[k] for k in ("index", "question", "source"))
        assert set(a["arms"]) == set(a["scores"]) == set(ARMS)
        assert sum(map(len, a["words"])) == r["cells"]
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
            ref = stack.enter_context((first.ROOT / "native.u8").open("rb"))
            archive = stack.enter_context(ZipFile(dest / "answers.zip", "x"))
            files = {
                name: stack.enter_context((dest / name).open("xb"))
                for name in sorted(FILES)
                if name.endswith((".u8", ".logits"))
            }
            summary = emit(pins, run.device, rows, storage, files, archive, ref)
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
