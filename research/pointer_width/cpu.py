"""Time the public CPU commands and audit the actual fixed-budget answering path."""

from collections import Counter
from statistics import median
import sys
from time import perf_counter

from equisymbol.edition import Edition, attach
from equisymbol.library import Dictionary
from research import replay_ilm_pointer as small, replay_ilm_refinement as old
from research.pointer_width import draw as emit
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

ROOT = emit.BASE
PLAN = emit.data.PROTOCOL
RESULT = ROOT / "serving.json"


def main(pin, freeze):
    start = perf_counter()
    root = cpu()
    note = ROOT / "result.json"
    assert __debug__ and sha(ROOT / "protocol.md") == PLAN and sha(note) == pin and not RESULT.exists()
    earned = read(ROOT / "recount.json")
    assert earned["result"] == pin and read(note)["policy"] == earned["policy"]
    assert sha(ROOT / "interpretation.json") == read(note)["interpretation"]
    assert read(ROOT / "interpretation.json")["bind"]["raw"] == freeze
    policy = earned["policy"]
    methods = ("full", "distilled")
    spec = emit.authenticated(freeze)
    weights = dict(
        full=(emit.prior.extract.file("full"), spec["bindings"]["training"]["original"]),
        narrow=(emit.fit.prior_fit.file("distilled"), spec["bindings"]["training"]["narrow"]),
    )
    docs = old.records(small.emit.EARLIER)
    rows = [r for r in emit.ledger(spec) if r["split"] == "previous" and r["uid"] < 64]
    assert len(rows) == len(docs) == 64 and all(
        r["uid"] == i and r["question"] == docs[i][0].fingerprint and r["page"] == docs[i][2]["page"]
        for i, r in enumerate(rows)
    )
    for k, v in spec["bindings"]["projection"].items():
        weights[k] = (emit.fit.file(k), v)
    assert tuple(weights) == emit.HEADS
    cold = [small.cli(*docs[i][:2], k, weights, i) for i in (0, 2) for k in methods]
    print("cli", [(case["arm"], case["process"]) for case in cold], flush=True)
    with Dictionary(old.SHELF) as pages:
        t = perf_counter()
        desk = Edition(pages, folder=old.FOLDER)
        parent = desk.model.pen
        elapsed = perf_counter() - t
        t = perf_counter()
        writers = {k: attach(parent, *f) for k, f in weights.items()}
        extra = perf_counter() - t
        first, second = emit.fit.pu.base(parent.writer.model)
        reuse = {}
        for k, w in writers.items():
            a, b = (
                (w.head.first, w.head.second)
                if k in ("initial", "narrow", "distilled")
                else (w.head.left, w.head.right)
            )
            reuse[k] = a.data_ptr() == first.data_ptr() and b.data_ptr() == second.data_ptr()
            assert reuse[k] == (k in ("narrow", "initial", "distilled"))
        info = small.Capture(writers, rows)
        info.mismatch = {k: Counter() for k in emit.ARMS}
        desk.model.pen = attach(parent, *weights["full"], inspect=info)
        for i, (u, v, r) in enumerate(docs):
            opened = desk.open(u)
            a = desk.write(opened, maximum=128)
            assert opened.visit.reference.record() == v["reference"]
            assert info.visits[i]["full"]["answer"] == a.visual.fingerprint
        for row in cold:
            trial = info.visits[row["uid"]]
            assert all(row[j] == trial[row["arm"]][j] for j in ("answer", "stop"))
            assert row["draft"] == trial["original"]["answer"]
        times = {k: [] for k in methods}
        for p in range(3):
            for k in methods if p % 2 == 0 else methods[::-1]:
                desk.model.pen = writers[k]
                row = []
                for i, (u, v, r) in enumerate(docs):
                    t = perf_counter()
                    obs = desk.open(u)
                    a = desk.write(obs, maximum=128)
                    row.append(perf_counter() - t)
                    assert (
                        obs.visit.reference.record() == v["reference"]
                        and obs.visit.entry.page.fingerprint == r["page"]
                    )
                    assert (
                        info.visits[i][k]["answer"] == a.visual.fingerprint
                        and info.visits[i][k]["stop"] == a.stop
                    )
                    assert info.visits[i]["original"]["answer"] == a.trace["emission"]["draft"]
                times[k].append(row)
                print("warm", k, p, sum(row), flush=True)
    summary = {}
    for k, seq in times.items():
        run = next(x for x in cold if x["arm"] == k)
        summary[k] = dict(
            median=median(map(sum, seq)),
            totals=list(map(sum, seq)),
            program=old.footprint(run["modules"]),
            data=old.footprint(run["assets"]),
        )
    write(
        RESULT,
        dict(
            bindings=dict(
                plan=PLAN,
                result=pin,
                freeze=freeze,
                program={
                    f: sha(f)
                    for f in (
                        "research/pointer_width/cpu.py",
                        "radial/ilm/residual.py",
                        "research/replay_ilm_pointer.py",
                        "research/replay_ilm_refinement.py",
                        "equisymbol/edition.py",
                        "equisymbol/consult.py",
                        "equisymbol/library.py",
                        "radial/ilm/second_ink.py",
                        "radial/ilm/pointer_update.py",
                        "radial/ilm/refinement.py",
                    )
                },
            ),
            historical=spec["replays"],
            methods=methods,
            chosen=policy,
            cpu_gpu_changes=info.mismatch,
            counts=info.counts,
            examples=info.sample,
            rows=info.visits,
            reuse=reuse,
            cold=cold,
            restore=elapsed,
            heads=extra,
            warm=times,
            summary=summary,
            cost=receipt(root, start),
        ),
    )
    print("complete", sha(RESULT), read(RESULT)["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
