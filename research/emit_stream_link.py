"""Collect the first choices, complete source intervals and match maps of all seven readers."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from radial import stream_print_link as metric
from radial.stream_unlabelled_reader import Input
from research import train_stream_link as training
from research import emit_stream_glance as base
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows

data = training.reserve
FIT_PROGRAM = "0c1f69d3c9a1c05200483adba3780a39c08098b7c7a1e35ab4ef8e006b439bf5"
NEW = data.PRIVATE / "outputs"
FREEZE = data.PUBLIC / "freeze.json"
MODES = ("exact", "learned", "cosine", "shuffled", "common")
REFERENCE = ("whole", "whole-learned")
ARMS = (*MODES, *REFERENCE)
FILES = {"answers.jsonl.gz", "answers.zip", *(k + ".logits" for k in ARMS)}
BATCH = 16
BOUND = (
    "research/emit_stream_link.py",
    *training.TAPES,
    *data.SOURCES,
    *base.BOUND,
    "research/emit_stream_glance.py",
)


def ready(fit, shift, admission):
    if (
        not __debug__
        or sha(training.REG) != FIT_PROGRAM
        or sha(training.DONE) != fit
        or sha(base.FREEZE) != admission
    ):
        raise ValueError("Both terminal fits and previous primary release required")
    bind = read(training.REG)
    link = read(training.DONE)
    teacher = read(base.FREEZE)["bindings"]
    if (
        teacher != base.fits(teacher["terminals"])
        or teacher["terminals"]["fits"]["shift"] != shift
        or bind["bindings"] != training.bind()
        or link["registration"] != FIT_PROGRAM
        or link["steps"] != training.COUNT
        or link["parameters"] != metric.PARAMETERS
        or link["sha256"] != sha(training.WEIGHT)
        or link["file"] != str(training.WEIGHT)
    ):
        raise ValueError("Invalid terminal files")
    return dict(
        matcher=fit,
        registration=FIT_PROGRAM,
        shift=shift,
        glance=admission,
        reference=base.PAGES,
        inputs=training.SOURCE,
        scripts={str(p): sha(p) for p in BOUND},
    )


def local(q, p):
    distinct = {}
    ids = np.array(
        [distinct.setdefault((g.width, g.height, g.rgba), len(distinct)) for g in (*q.cells, *p.cells)],
        np.int32,
    )
    return ids


def masks(ink, ids, q, old, links):
    learned = links.infer(ink, ids, q)
    raw = links.infer(ink, ids, q, raw=True)
    cross = {"learned": learned, "cosine": raw, "shuffled": metric.shifted(learned)}
    aliases = dict(exact=ids, common=old)
    aliases.update({k: metric.collapse(ids, q, m) for k, m in cross.items()})
    flags = {k: metric.runs(x, q) for k, x in aliases.items()}
    for v in cross:
        assert np.all(flags[v] >= flags["exact"])
    audit = dict(
        links={k: list(map(list, m.items())) for k, m in cross.items()},
        codes={k: sha256(v.tobytes()).hexdigest() for k, v in flags.items()},
    )
    return flags, audit


def observation(state, requests, matcher):
    pix = state.bank.cpu().numpy()
    indices = state.page.source.cpu().numpy()
    saved = state.page.layout.cpu().numpy()
    layouts = {k: saved.copy() for k in MODES}
    rows = []
    for i, (case, q, p, original) in enumerate(requests):
        ids = local(q, p)
        n = len(ids)
        coords = np.empty(ids.max() + 1, np.int32)
        coords[ids] = indices[i, :n]
        assert np.array_equal(coords[ids], indices[i, :n]) and len(set(coords)) == len(coords)
        flags, audit = masks(pix[coords], ids, len(q), local(q, original), matcher)
        for k in MODES:
            layouts[k][i, :n, 8:] = flags[k] * 255
        rows.append(dict(**case, sizes=[len(q), len(p)], relation=audit, arms={}, scores={}))
    assert np.array_equal(layouts["exact"], saved)
    return {k: torch.as_tensor(m, device=state.bank.device) for k, m in layouts.items()}, rows


def capture(folder, small, teacher, matcher):
    start = perf_counter()
    stream = iter(data.inputs(training.SOURCE))
    seen = set()
    rows = []
    counts = Counter()
    times = Counter()

    def tick():
        if small.device.type == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        files = {k: stack.enter_context((folder / (k + ".logits")).open("xb")) for k in ARMS}
        while pack := list(islice(stream, BATCH)):
            pairs = [(q, p) for _, q, p, _ in pack]
            now = tick()
            x = small.observe(pairs)
            times["small_camera"] += tick() - now
            now = tick()
            y = teacher.observe(pairs)
            times["reference_camera"] += tick() - now
            base.equal_source(x, y)
            now = tick()
            layouts, records = observation(x, pack, matcher)
            times["comparisons"] += tick() - now
            rows.extend(records)
            for k in ARMS:
                model, measure = (small, x) if k in MODES else (teacher, y)
                key = k if k in MODES else ("exact" if k == "whole" else "learned")
                changed = Input(measure.page._replace(layout=layouts[key]), measure.bank)

                def save(v, scores, changed=changed, k=k, records=records):
                    assert v is changed
                    counts["legal"] += base.previous.store_logits(k, files[k], records, scores)

                now = tick()
                answers = model.choose(pairs, changed, record=save)
                times[k] += tick() - now
                for (_, p), out, r in zip(pairs, answers, records, strict=True):
                    r["arms"][k] = base.emit_row(out, k, p, archive, seen)
                    counts[k] += 1
            if len(rows) % 128 == 0:
                print(len(rows), counts["legal"], round(tick() - start, 2), flush=True)
    assert set(p.name for p in folder.iterdir()) == FILES - {"answers.jsonl.gz"}
    assert all(list(r["arms"]) == list(r["scores"]) == list(ARMS) for r in rows)
    assert len(rows) == read(data.SCHEDULE)["n"] and all(counts[k] == len(rows) for k in ARMS)
    save_rows(folder / "answers.jsonl.gz", rows)
    return dict(
        files={f: sha(folder / f) for f in sorted(FILES)},
        counts=counts,
        streams=len(rows),
        unique=len(seen),
        times=times,
        seconds=tick() - start,
    )


def authenticated(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("External digest of all emissions required")
    release = read(FREEZE)
    b = release["bindings"]
    if (
        b != ready(b["matcher"], b["shift"], b["glance"])
        or set(release["files"]) != FILES
        or any(sha(NEW / key) != v for key, v in release["files"].items())
    ):
        raise ValueError("Changed release or bindings")
    rows = list(load_rows(NEW / "answers.jsonl.gz", release["files"]["answers.jsonl.gz"]))
    assert len(rows) == release["streams"] == read(data.SCHEDULE)["n"]
    return rows, release


@torch.inference_mode()
def main(fit, shift, admission):
    t = perf_counter()
    if NEW.exists() or FREEZE.exists():
        raise FileExistsError("Preserve complete output archive")
    torch.set_num_threads(1)
    base.previous.fit.data.lens.numerical()
    with training.job(0.64) as owner, TemporaryDirectory(dir=data.PRIVATE) as tmp:
        assert owner.gpus == (0,)
        before = training.energy(owner.gpus)
        pins = ready(fit, shift, admission)
        small = base.Reader.load("shift", shift, device=owner.device)
        teacher = base.whole.load(base.PAGES, device=owner.device)
        assert teacher.joint is None
        matcher = metric.Link.load(fit)
        folder = Path(tmp)
        record = capture(folder, small, teacher, matcher)
        assert pins == ready(fit, shift, admission)
        cost = training.resources(t)
        assert (
            cost["wall_seconds"] < 5400
            and cost["allocated"] < 19 * 2**30
            and cost["cgroup_peak"] <= 16 * 2**30
            and not cost["swap"]
        )
        record.update(bindings=pins, energy_mJ=[before, training.energy(owner.gpus)], cost=cost)
        folder.rename(NEW)
        write(FREEZE, record)
        print(sha(FREEZE), record["counts"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
