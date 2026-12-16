"""Measure an interactive page, with ordinary full reads as the control.

Every answer and reading is checked after timing. The held benchmark arm has
access to the published question-image manifest and original responses only.
"""

from collections import Counter
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol.open_page import open_page, _look, _look_cuda
from research.alphabet_attention import emit as earlier
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.visual_reading import emit as base, reserve
from research.visual_uncertainty import emit as old
from research.answer_prediction.time import sync
from .rank import minor


PUBLIC = Path("evidence/stream-v1/open-page")
PRIVATE = Path(".local/stream-v1/open-page")
PLAN = "3636d7b5918819ffa29f3a38d5c8a4ad2cc1ba056c79061b48d2725d113d1b73"
CODE = sorted(
    {
        *earlier.CODE,
        "equisymbol/open_page.py",
        "research/open_page/compare.py",
        "research/open_page/rank.py",
    }
)
CPU = PUBLIC / "cpu.json"
GPU = PUBLIC / "result.json"
TASKS = ("separate", "retained")


def authenticate(pin):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Original protocol required")
    release = earlier.closed(pin)
    return release, dict(single=pin, protocol=PLAN, code={p: sha(p) for p in CODE})


def open_reader(release, device):
    t = perf_counter()
    model, inventory = earlier.transfer.load(release["bindings"]["assembly"], "interaction", device)
    r = earlier.AlphabetReader(model, capture=device.type == "cuda")
    sync(device)
    wall = perf_counter() - t
    assert inventory["total"] == 21_156_826
    assert base.hash_cells(r.register) == release["register"]
    return r, dict(inventory=inventory, seconds=wall, aux_bytes=r.aux_bytes)


def field_bytes(field):
    return json.dumps(old.scan(field), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


# A bound scope for exactly one encoded page. The first answer pays for the
# opening. The second may reuse only the optical state. No task key enters.
class Reading:
    def __init__(self, reader):
        self.reader = reader
        self.model = reader.model
        self.page = None
        self.opening_ns = None
        self.original = None
        self.failure = None

    def observe(self, q, raw, *, controls):
        if controls:
            raise ValueError("Use complete posterior extraction")
        if self.opening_ns is None:
            self.original = raw
            t = perf_counter_ns()
            try:
                self.page = open_page(self.reader, raw)
            except ValueError as exc:
                self.failure = str(exc)
            sync(self.reader.device)
            self.opening_ns = perf_counter_ns() - t
        elif self.original is not raw:
            raise ValueError("Expected the same encoded page")
        if self.failure is not None:
            raise ValueError(self.failure)
        return self.page.observe(q)

    @property
    def attention(self):
        return self.reader.attention


def one(system, raw, query):
    return old.query(
        system,
        query,
        raw,
        "runs",
        False,
        system.reader.device if isinstance(system, Reading) else system.device,
    )


def pack(result):
    field, reply, record, timing = result
    value = record.copy()
    if reply is not None:
        value.update(
            (k, sha256(base.serialize(getattr(reply, k))).hexdigest()) for k in ("visual", "evidence")
        )
    if field is not None:
        value["scan"] = sha256(field_bytes(field)).hexdigest()
    return value


def compare(out, archive):
    # Include the raw field's assignments and all optical confidences in scan.
    x, y = out.copy(), archive.copy()
    left, right = x.pop("score", None), y.pop("score", None)
    drift = None if left is None or right is None else abs(left - right)
    return dict(
        identical=x == y,
        score_equal=left == right,
        score_error=drift,
        failed=x["error"] is not None,
        digest=sha256(json.dumps(out, sort_keys=True, allow_nan=False).encode()).hexdigest(),
    )


@torch.inference_mode()
def train_check(reader):
    faces = {k: reserve.Print(k) for k in reserve.FONTS}
    counts = Counter()
    max_abs = 0.0
    details = []
    for group, j, q, body in islice(earlier.index.original(), 32):
        pic = faces["en" if not group else "zh"].print(body)[0]
        for view in reserve.VIEWS:
            raw = reserve.encode(pic, view)
            page = open_page(reader, raw)
            a = page.observe(q)
            b = reader.observe(q, raw, controls=False)
            assert field_bytes(a.field) == field_bytes(b.field)
            counts["fields"] += 1
            if a.head is None:
                assert b.head is None
                counts["oversize"] += 1
                continue
            assert torch.equal(a.head, b.head)
            assert torch.equal(a.mean, b.mean)
            assert np.array_equal(a.expected, b.expected)
            assert page.stream().fingerprint == b.field.stream().fingerprint
            reply = page.ask(q)
            other = b.answer(reader.attention)
            assert reply.left == other.left and reply.right == other.right
            assert reply.probability == other.probability
            for k in ("visual", "evidence"):
                assert base.serialize(getattr(reply, k)) == base.serialize(getattr(other, k))
            # Probe a *subsequent* unknown-shaped question before the original is asked again.
            probe = page.stream(reply.left, min(reply.right, reply.left + 3))
            if len(probe) + len(page) <= 960:
                changed = page.observe(probe)
                assert torch.isfinite(changed.head).all()
                counts["reentry"] += 1
            again = page.observe(q)
            assert torch.equal(again.mean, b.mean) and np.array_equal(again.expected, b.expected)
            counts["answers"] += 1
            # Independently recover dense optical class probabilities in
            # bounded chunks. Never retain a page by alphabet table.
            state = page._state
            _, query, keep, _ = reader._question(a.question)
            use = _look_cuda if reader.device.type == "cuda" else _look
            same = use(state, reader.keys, reader.scale, query, keep)
            for start in range(0, len(page), 32):
                part = slice(start, start + 32)
                logs = (state.keys[part] @ reader.keys.T).float() * reader.scale
                prob = logs.softmax(-1)
                prob[state.gaps[part]] = 0
                prob[state.gaps[part], 0] = 1
                exp = prob.index_select(1, query) * keep[None, :]
                err = float((exp - same[:, part].T).abs().max())
                assert np.isfinite(err)
                max_abs = max(max_abs, err)
                counts["coordinates"] += exp.numel()
            details.append(
                [j, view, reply.left, reply.right, reply.evidence.fingerprint, reply.visual.fingerprint]
            )
    assert counts["fields"] == 64 and counts["answers"] > 0 and counts["reentry"] > 0
    assert max_abs < 0.02
    return dict(
        counts=counts,
        dense_difference=max_abs,
        signatures=sha256(json.dumps(details).encode()).hexdigest(),
    )


def questions(release):
    s = earlier.STUDY
    _, docs, photos = base.enrollment(s)
    rows = load_rows(s.archive / "calls.gz", release["files"]["calls.gz"])
    original = {}
    with ZipFile(s.archive / "answers.zip") as z, ZipFile(s.archive / "crops.zip") as crops:
        checked = set()
        for meta, old_row in zip(
            base.work(s, docs, photos, "streamed"),
            (a for a in rows if a["camera"] == "streamed"),
            strict=True,
        ):
            assert {k: old_row[k] for k in meta} == meta
            if meta["condition"] != "aligned":
                continue
            i = meta["ordinal"]
            slot = meta["slot"]
            prompt = docs[i]["questions"][slot]
            assert sha256(prompt.encode()).hexdigest() == meta["question"]
            view = meta["format"]
            key = (i, view)
            obj = original.setdefault(key, dict(page=meta["raster"], timed=meta["clock"], turns=[]))
            assert (
                slot == len(obj["turns"])
                and meta["clock"] == obj["timed"]
                and obj["page"] == meta["raster"]
            )
            reply = old_row["reply"]
            for a, folder in (("scan", crops), ("visual", z), ("evidence", z)):
                if a not in reply:
                    continue
                h = reply[a]
                if (a, h) not in checked:
                    assert sha256(folder.read(h)).hexdigest() == h
                    checked.add((a, h))
            obj["turns"].append((prompt, reply))
    assert len(original) == 1024 and sum(x["timed"] for x in original.values()) == 128
    assert all(len(x["turns"]) == 2 for x in original.values())
    return original


def pair(reader, task, step, item, full_image, i, view, order):
    # The measurement never takes a reference, answer or document ID.
    # Postpone serialization and byte comparisons until both answers exist.
    prompts = [item["turns"][j][0] for j in order]
    assert task in TASKS
    system = reader if task == "separate" else Reading(reader)
    observed = [one(system, full_image, prompt) for prompt in prompts]
    answers = []
    for j, result in zip(order, observed, strict=True):
        data = pack(result)
        ck = compare(data, item["turns"][j][1])
        answers.append(dict(slot=j, **result[-1], **ck))
    row = dict(task=task, sweep=step, document=i, view=view, turns=answers)
    if task == "retained":
        row.update(
            opening=system.opening_ns, storage=None if system.page is None else system.page.storage()
        )
        assert 0 <= row["opening"] <= answers[0]["physical"]
    return row


def run(reader, original, device, owner, start):
    rows = []
    costs = []
    timings = 0
    with ZipFile(earlier.STUDY.archive / "pages.zip") as pages:
        for step in range(-2, 3):
            keys = list(original)
            if step >= 0:
                keys = [k for k in keys if original[k]["timed"]]
            reverse = step in (-1, 1)
            if reverse:
                keys.reverse()
            order = (1, 0) if reverse else (0, 1)
            arms = ("retained",) if step < 0 else TASKS[::-1] if reverse else TASKS
            for task in arms:
                sync(device)
                torch.cuda.reset_peak_memory_stats(device)
                initial = base.train.energy(owner.gpus)
                cost = dict(task=task, sweep=step, resident=torch.cuda.memory_allocated(device))
                for i, view in keys:
                    item = original[i, view]
                    raw = pages.read(item["page"])
                    assert sha256(raw).hexdigest() == item["page"]
                    rows.append(pair(reader, task, step, item, raw, i, view, order))
                    if step >= 0:
                        timings += 1
                sync(device)
                final = base.train.energy(owner.gpus)
                costs.append(
                    dict(
                        **cost,
                        peak=torch.cuda.max_memory_allocated(device),
                        reserved=torch.cuda.max_memory_reserved(device),
                        energy=[initial, final],
                    )
                )
                print(
                    "cumulative pairs",
                    step,
                    task,
                    len(rows),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
                base.train.guard(start)
    assert timings == 768 and len(rows) == 2816
    return rows, costs


def summary(rows):
    report = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        checks = [c for r in group for c in r["turns"]]
        table = {}
        for view in reserve.VIEWS:
            timed = [r for r in group if r["view"] == view and r["sweep"] >= 0]
            assert len(timed) == 192
            table[view] = dict(
                n=len(timed),
                first_ns=median(r["turns"][0]["ns"] for r in timed),
                second_ns=median(r["turns"][1]["ns"] for r in timed),
                pair_ns=median(sum(c["ns"] for c in r["turns"]) for r in timed),
                physical_ns=median(sum(c["physical"] for c in r["turns"]) for r in timed),
                opening_ns=median(r["opening"] for r in timed) if task == "retained" else None,
                pairs_by_pass_ns=[
                    median(sum(c["ns"] for c in r["turns"]) for r in timed if r["sweep"] == j)
                    for j in range(3)
                ],
                failures=sum(c["failed"] for r in timed for c in r["turns"]),
            )
        report[task] = dict(
            checks=len(checks),
            failures=sum(x["failed"] for x in checks),
            identical=sum(x["identical"] for x in checks),
            score_equal=sum(x["score_equal"] for x in checks),
            score_drift=max((x["score_error"] or 0.0) for x in checks),
            timing=table,
        )
    memory = [x["storage"] for x in rows if x["sweep"] == -2 and x["storage"]]
    states = {
        k: dict(
            sum=sum(s[k] for s in memory),
            median=median(s[k] for s in memory),
            max=max(s[k] for s in memory),
        )
        for k in memory[0]
    }
    clean = all(x["identical"] == x["checks"] == x["score_equal"] for x in report.values())
    speed = {
        view: report["separate"]["timing"][view]["pair_ns"]
        / report["retained"]["timing"][view]["pair_ns"]
        for view in reserve.VIEWS
    }
    return dict(
        tasks=report,
        complete=clean,
        median_speedup=speed,
        qualified=clean and min(speed.values()) > 1,
        opened=len(memory),
        retained_states=sum(s["features"] > 0 for s in memory),
        stored=states,
    )


def finish(path, report):
    write(path, report)
    assert read(path) == json.loads(json.dumps(report, allow_nan=False))
    print("published", str(path), sha(path), flush=True)


@torch.inference_mode()
def main(backend, pin):
    start = perf_counter()
    if backend == "cpu":
        from research.emit_stream_inline import cpu, receipt

        if CPU.exists():
            raise FileExistsError(CPU)
        root = cpu()
        base.numerical()
        release, b = authenticate(pin)
        reader, setup = open_reader(release, torch.device("cpu"))
        practice = train_check(reader)
        assert authenticate(pin)[1] == b
        costs = receipt(root, start)
        assert costs["seconds"] < 1200 and not costs["swap_bytes"]
        return finish(CPU, dict(bindings=b, setup=setup, practice=practice, cost=costs))
    if backend != "gpu":
        raise ValueError(backend)
    ledger = PRIVATE / "pairs.gz"
    if GPU.exists() or ledger.exists():
        raise FileExistsError(GPU)
    base.train.bounds(20, True)
    base.numerical()
    release, b = authenticate(pin)
    original = questions(release)
    with base.train.job(0.68) as owner:
        assert owner.world == 1
        device = owner.device
        before = base.train.energy(owner.gpus)
        reader, setup = open_reader(release, device)
        rank = minor(reader.keys.cpu().numpy())
        practice = train_check(reader)
        print("training replay", practice, "rank", rank["rank_at_least"], flush=True)
        initial_cost = base.train.guard(start)
        rows, costs = run(reader, original, device, owner, start)
        data = summary(rows)
        assert authenticate(pin)[1] == b
        digest = save_rows(ledger, rows)
        assert list(load_rows(ledger, digest)) == rows
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < 1800
        finish(
            GPU,
            dict(
                bindings=b,
                setup=setup,
                rank=rank,
                practice=practice,
                warmup=initial_cost,
                before=before,
                sweeps=costs,
                pairs=digest,
                result=data,
                cost=cost,
            ),
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
