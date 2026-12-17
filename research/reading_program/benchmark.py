"""A complete request replay, with training-only admission and no answer labels."""

from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol import reading_program as program
from research.reading_confirmation import emit as archive
from research.reading_time import stages
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write


PUBLIC = Path("evidence/stream-v1/reading-program")
LOCAL = Path(".local/stream-v1/reading-program")
PLAN = "50254ace55f37eadb578843bc55fd6a616500584dc01e2e0759dff4390cd6cf7"
SEED = 603164
METHODS = ("flow", "program")
base = archive.base
r = archive.r
q = archive.q
FILES = (
    "equisymbol/reading_program.py",
    "equisymbol/reading_program_tiles.py",
    "equisymbol/page_flow.py",
    "equisymbol/alphabet_tiles.py",
    "equisymbol/visual_moments.py",
    "equisymbol/visual_runs.py",
    "research/reading_program/benchmark.py",
    "research/reading_time/stages.py",
    "research/reading_confirmation/emit.py",
    "research/visual_uncertainty/emit.py",
)


def bind(choice, rule):
    if not __debug__ or rule != PLAN or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Check the design before starting")
    spec = archive.selection.verified(choice)["methods"]["reader"]
    assert spec["page"] == "flow" and spec["inference"] == "runs"
    return dict(choice=choice, protocol=rule, reader=spec, code={k: sha(k) for k in FILES})


def admit(pins, trial, digest, qwen, previous):
    if sha(PUBLIC / "training.json") != trial:
        raise ValueError("Original terminal trial required")
    result = read(PUBLIC / "training.json")
    assert result["bindings"] == pins and result["admitted"]
    assert sha(LOCAL / "training.gz") == result["ledger"]
    a = archive.closed(digest)
    assert a["bindings"]["decision"] == pins["choice"]
    assert a["bindings"]["methods"]["reader"] == pins["reader"]
    assert sha(r.PUBLIC / "generator.json") == qwen and sha(r.PUBLIC / "result.json") == previous
    assert read(r.PUBLIC / "result.json")["inputs"] == [digest, qwen]
    return dict(**pins, trial=trial, archive=digest, reference=qwen, comparison=previous)


def rotate(device):
    from radial.stream_visual_encoder import rotate as ref
    from equisymbol.reading_program_tiles import turns

    rng = torch.Generator(device=device).manual_seed(SEED)
    count = 0
    for heads in [4, 8]:
        for n in [1, 2, 31, 49, 95, 96, 128, 193, 241, 384, 576, 768, 960]:
            x = torch.randn((1, n, 3, heads, 64), generator=rng, device=device, dtype=torch.bfloat16)
            phase = torch.randn((2, 1, n, 1, 32), generator=rng, device=device, dtype=x.dtype)
            a, b, c = turns(x, phase)
            for u, v in [(a, x[:, :, 0]), (b, x[:, :, 1])]:
                assert torch.equal(u, ref(v, phase))
                count += u.numel()
            assert torch.equal(c, x[:, :, 2])
    return count


def open_models(spec, device):
    torch.cuda.reset_peak_memory_stats(device)
    t = perf_counter()
    flow, inventory, register, aux = archive.selection.restore(spec, device)
    torch.cuda.synchronize(device)
    ready = perf_counter()
    used = torch.cuda.memory_allocated(device)
    assert inventory["total"] == spec["parameters"] and type(flow) == program.flow.FlowReader
    fitted = program.Program(flow.language)
    torch.cuda.synchronize(device)
    finish = perf_counter()
    extra = torch.cuda.memory_allocated(device) - used
    assert base.hash_cells(fitted.register) == register and fitted.kernels_info == flow.kernels_info
    assert flow.language is fitted.language and flow.net is fitted.net and fitted.aux_bytes == aux
    return dict(flow=flow, program=fitted), dict(
        restore_seconds=ready - t,
        added_seconds=finish - ready,
        initial_device_bytes=used,
        added_device_bytes=extra,
        derived_device_bytes=aux,
        matrices=fitted.packed_bytes,
        staging_host_bytes=fitted.host_bytes,
        software_bytes=sum(Path(f).stat().st_size for f in FILES[:2]),
        inventory=inventory,
        register=register,
    )


def one(model, raw, query, erased=False):
    return archive.runs.query(model, query, raw, "runs", erased, model.device)


def sweep(target, observed):
    """All drift numbers here are about observations, never reference answers."""
    drift = {}
    for key in ["head", "mean", "expected"]:
        u, v = getattr(target, key), getattr(observed, key)
        if isinstance(u, torch.Tensor):
            u, v = u.float().cpu().numpy(), v.float().cpu().numpy()
        drift[key] = float(np.max(np.abs(u - v))) if u.shape == v.shape else None
    return drift


def counts(left, right):
    a, b = left.field, right.field
    exact = dict(
        boxes=np.array_equal(a.boxes, b.boxes),
        choices=np.array_equal(a.choices, b.choices),
        probabilities=np.array_equal(a.confidence, b.confidence),
        cuts=a.stream() == b.stream(),
        proposals=a.stream(proposed=True) == b.stream(proposed=True),
        question=left.question == right.question,
    )
    return exact, sweep(left, right)


def brief(rows):
    return dict(
        calls=len(rows),
        seconds=sum(rows) / 1e9,
        median_ms=median(rows) / 1e6,
        p95_ms=float(np.percentile(rows, 95)) / 1e6,
    )


def summarize_trial(ledger):
    summary = {}
    for view in sorted({r["view"] for r in ledger}):
        rows = [r for r in ledger if r["view"] == view]
        assert len(rows) == 32 and sorted(r["index"] for r in rows) == list(range(32))
        assert all(len(r["times"]) == 5 for r in rows)
        timing = {arm: brief([e[arm] for r in rows for e in r["times"]]) for arm in METHODS}
        summary[view] = dict(
            timing=timing,
            ratio=timing["flow"]["seconds"] / timing["program"]["seconds"],
            matched=sum(r["reply"] for r in rows),
            repeatable=sum(r["repeatable"] for r in rows),
            fields={k: sum(r["same"][k] for r in rows) for k in rows[0]["same"]},
            max_error={
                k: None if any(r["drift"][k] is None for r in rows) else max(r["drift"][k] for r in rows)
                for k in rows[0]["drift"]
            },
            score=max(r["score"] for r in rows),
        )
    ok = len(summary) == 2 and all(
        vals["matched"] == vals["repeatable"] == 32
        and vals["score"] == 0
        and min(vals["fields"].values()) == 32
        and vals["ratio"] >= 1 / 0.90
        for vals in summary.values()
    )
    return dict(views=summary, admitted=ok)


def training(models):
    pages = list(stages.cases())
    assert len(pages) == 64
    ledger = {}
    expected = {}
    for key, raw, question in pages:
        pair = []
        record = []
        for name in METHODS:
            model = models[name]
            obs = model.observe(question, raw, controls=False)
            ans = obs.answer(model.attention)
            pair.append(obs)
            record.append(stages.key(ans, ans.spelling()))
            _, response, detail, _ = one(model, raw, question)
            assert not detail["error"] and stages.key(response, response.spelling()) == record[-1]
            expected[key, name] = detail
        same, drift = counts(*pair)
        ledger[key] = dict(
            view=key[0],
            index=key[1],
            source=sha256(raw).hexdigest(),
            question=sha256(question.encode()).hexdigest(),
            same=same,
            drift=drift,
            reply=record[0] == record[1],
            scores=[value[2] for value in record],
            score=abs(record[0][2] - record[1][2]),
            keys=[sha256(repr(x).encode()).hexdigest() for x in record],
            sites=len(pair[0].field),
            repeatable=True,
            times=[],
        )
    print("original inputs checked", len(ledger), flush=True)
    for j in range(5):
        for key, raw, question in pages[:: (-1 if j % 2 else 1)]:
            row = ledger[key]
            block = {}
            for name in METHODS[:: (-1 if (j + key[1]) % 2 else 1)]:
                field, ans, record, clock = one(models[name], raw, question)
                block[name] = clock["ns"]
                row["repeatable"] &= record == expected[key, name]
            row["times"].append(block)
    rows = list(ledger.values())
    return rows, summarize_trial(rows)


def paired(samples, n=10000):
    result = {}
    for view in r.VIEWS:
        picked = [s for s in samples if s["format"] == view]
        assert len(picked) == 384
        times = {}
        for name in METHODS:
            totals = [sum(t[name] for t in picked if t["sweep"] == j) / 1e9 for j in range(3)]
            times[name] = brief([t[name] for t in picked]) | dict(
                passes=totals, pass_median=median(totals)
            )
        rng = np.random.Generator(np.random.PCG64(SEED))
        rep = np.zeros((n, 2), np.float64)
        original = np.zeros(2, np.float64)
        for collection in r.NAMES:
            block = [t for t in picked if t["key"] == collection]
            ids = sorted(set(t["ordinal"] for t in block))
            assert len(ids) == q.TAKE == 16
            units = []
            for i in ids:
                pieces = [t for t in block if t["ordinal"] == i]
                assert len(pieces) == 6 and {(t["slot"], t["sweep"]) for t in pieces} == {
                    (a, j) for a in (0, 1) for j in range(3)
                }
                units.append([sum(t[k] for t in pieces) for k in METHODS])
            totals = np.asarray(units, dtype="f8")
            original += totals.sum(0)
            rep += totals[rng.integers(0, len(ids), size=(n, len(ids)))].sum(1)
        result[view] = dict(
            **times,
            ratio_total=float(original[0] / original[1]),
            interval=np.percentile(rep[:, 0] / rep[:, 1], [2.5, 97.5]).tolist(),
            paired=n,
            unchanged=sum(t["equal"] for t in picked),
            median_pass_ratio=times["flow"]["pass_median"] / times["program"]["pass_median"],
        )
    return result


class Bytes:
    """Compare serialized pixels inside the original archive. No answer key."""

    def __init__(self, directory):
        self.infile = directory
        self.missing = 0

    def writestr(self, digest, body):
        if digest not in self.infile.NameToInfo or self.infile.read(digest) != body:
            self.missing += 1


def replay(models, pins, owner, started):
    evidence = archive.closed(pins["archive"])
    verified = read(r.PUBLIC / "result.json")
    _, docs = q.inputs(evidence["bindings"]["plan"])
    photos = read(q.LEDGER)
    original = [
        row
        for row in load_rows(archive.FOLDER / "calls.gz", evidence["files"]["calls.gz"])
        if row["camera"] == "reader"
    ]
    meta = list(archive.work(docs, photos, "reader"))
    assert len(meta) == len(original) == 2048
    assert all(m == {k: s[k] for k in m} for m, s in zip(meta, original, strict=True))
    uses = {}
    calls = []
    times = []
    energy = []
    with ExitStack() as stack:

        def opened(label):
            return stack.enter_context(ZipFile(archive.FOLDER / (label + ".zip")))

        pages = opened("pages")
        for name in METHODS:
            cuts, answers = Bytes(opened("crops")), Bytes(opened("answers"))
            files = pages, cuts, answers, set(), set()
            checks = {}
            uses[name] = files, checks
            before = base.train.energy(owner.gpus)
            for i, (m, s) in enumerate(zip(meta, original, strict=True)):
                row = archive.one("runs", models[name], m, docs, files, checks, owner.device)
                calls.append(
                    dict(index=i, method=name, equal=row["reply"] == s["reply"], reply=row["reply"])
                )
            energy.append(dict(name=name, board=[before, base.train.energy(owner.gpus)]))
            print("replayed", name, "mismatch", sum(not v["equal"] for v in calls), flush=True)
            base.train.guard(started)
        for view in r.VIEWS:
            for step in range(3):
                current = [
                    i for j, i in q.sweeps(original) if step == j and original[i]["format"] == view
                ]
                assert len(current) == 128
                period = {}
                for name in METHODS[:: (-1 if (step + r.VIEWS.index(view)) % 2 else 1)]:
                    before = base.train.energy(owner.gpus)
                    period[name] = {
                        i: archive.one("runs", models[name], meta[i], docs, *uses[name], owner.device)
                        for i in current
                    }
                    after = base.train.energy(owner.gpus)
                    energy.append(dict(name=name, view=view, step=step, board=[before, after]))
                for i in current:
                    a, b = [period[k][i] for k in METHODS]
                    times.append(
                        dict(
                            index=i,
                            format=view,
                            key=meta[i]["key"],
                            ordinal=meta[i]["ordinal"],
                            slot=meta[i]["slot"],
                            sweep=step,
                            flow=a["ns"],
                            program=b["ns"],
                            equal=a["reply"] == b["reply"] == original[i]["reply"],
                        )
                    )
                base.train.guard(started)
        mismatches = {k: [v[0][j].missing for j in (1, 2)] for k, v in uses.items()}
    timings = paired(times)
    generator = read(r.PUBLIC / "generator.json")
    boards = {e["boards"][0]["uuid"] for scope in energy for e in scope["board"]}
    same_device = boards == {generator["energy"][0]["boards"][0]["uuid"]}
    for view in r.VIEWS:
        history = verified["timing"]["qwen-" + view]
        assert history["unchanged"] == 384
        native = timings[view]["program"]
        timings[view]["historical_generator"] = dict(
            clock=history["full"],
            pass_ratio=history["full"]["median_seconds"] / native["pass_median"],
            single_ratio=history["full"]["median_ms"] / native["median_ms"],
            same_card=same_device,
        )
    agree = sum(x["equal"] for x in calls)
    ok = bool(
        agree == 4096
        and not any(any(x) for x in mismatches.values())
        and all(g["interval"][0] > 1.10 and g["unchanged"] == 384 for g in timings.values())
    )
    return calls + times, dict(
        outputs=len(calls),
        identical=agree,
        comparisons=timings,
        unmatched_payloads=mismatches,
        admitted=ok,
        intervals=energy,
    )


@torch.inference_mode()
def main(mode, choice, rule, *extra):
    t = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if mode not in ("training", "replay"):
        raise ValueError(mode)
    b = bind(choice, rule)
    if mode == "replay":
        b = admit(b, *extra)
    else:
        assert not extra
    out = PUBLIC / (mode + ".json")
    ledger = LOCAL / (mode + ".gz")
    if out.exists() or ledger.exists():
        raise FileExistsError(out)
    with base.train.job(0.68) as owner:
        assert owner.world == 1
        before = base.train.energy(owner.gpus)
        rotate_count = rotate(owner.device)
        models, cost = open_models(b["reader"], owner.device)
        ready = base.train.guard(t)
        print("device programs loaded", rotate_count, ready["allocated"], flush=True)
        if mode == "training":
            rows, summary = training(models)
        else:
            rows, summary = replay(models, b, owner, t)
        board = base.train.energy(owner.gpus)
        stamp = save_rows(ledger, rows)
        assert list(load_rows(ledger, stamp)) == rows
        assert b["code"] == bind(choice, rule)["code"]
        cost_all = base.train.guard(t)
        assert cost_all["wall_seconds"] < (1800 if mode == "training" else 3600)
        write(
            out,
            dict(
                bindings=b,
                summary=summary,
                ledger=stamp,
                setup=cost,
                counters=dict(models["program"].counts),
                rotation_elements=rotate_count,
                board=[before, board],
                ready=ready,
                cost=cost_all,
                joules=(board["boards"][0]["millijoules"] - before["boards"][0]["millijoules"]) / 1000,
                admitted=summary["admitted"],
            ),
        )
        print("terminal", mode, summary["admitted"], sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
