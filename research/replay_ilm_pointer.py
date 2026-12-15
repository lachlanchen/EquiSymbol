"""Replay the shared-position policy against the emitted cells and exemplar addresses."""

from collections import Counter
from itertools import zip_longest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys
import subprocess

from equisymbol.edition import Edition, attach
from equisymbol.library import Dictionary
from research import emit_ilm_pointer as emit, replay_ilm_refinement as old
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from radial.ilm.second_ink import draft
from radial.stream_ink_sheet import unpack, sheet
from radial.stream_folio import Folio
from radial.stream_visible_reply import DRAW, LIFT

ROOT = emit.BASE / "cpu"
PLAN = "f1d38efc6e6c4439818191415ef6deebeca7b73c80243a2352ad1aa7ef304935"
RESULT = ROOT / "result.json"
PRED = "a168e94a84079dc83771ac78b33eac0bfb2c65fd2ef4400de592cad56cccddf6"
RUNNER = old.RUNNER.replace("equisymbol.consult", "equisymbol.edition")


def signature(w):
    return [(r["verb"], r.get("begin"), r.get("end"), r["offset"], r["width"]) for r in w["trace"]]


def diff(a, b):
    x, y = signature(a), signature(b)
    first = next((j for j, (i, k) in enumerate(zip_longest(x, y)) if i != k), None)
    return dict(
        actions=x != y, pixels=a["answer"] != b["answer"], stop=a["stop"] != b["stop"], first=first
    )


def previous(spec):
    prev = emit.prior.authenticated(emit.EARLIER)
    saved = (r for r in emit.prior.ledger(prev) if r["split"] == "previous")
    rows = (r for r in emit.ledger(spec) if r["split"] == "previous")
    counts = {k: Counter() for k in ("original", "full", "rank4")}
    examples = {k: [] for k in counts}
    selected = []
    for i, (a, b) in enumerate(zip(saved, rows, strict=True)):
        assert a["uid"] == b["uid"] == i and all(a[k] == b[k] for k in ("question", "page", "length"))
        for k, c in counts.items():
            d = diff(a["replies"][k], b["replies"][k])
            c.update({name: int(v) for name, v in d.items() if name != "first"})
            if any(d.values()):
                examples[k].append(dict(uid=i, **d))
        if i < 64:
            selected.append(b)
    assert i == 1023 and len(selected) == 64
    assert all(
        c[name] == spec["replays"][k + "_" + name]
        for k, c in counts.items()
        for name in ("pixels", "stop")
    )
    return dict(n=i + 1, changed=counts, where=examples), selected


def cli(u, v, k, weights, uid):
    with TemporaryDirectory() as tmp:
        w, pin = weights[k]
        path = Path(tmp)
        (path / "q.html").write_bytes(sheet(u))
        out = path / "reply"
        args = [
            sys.executable,
            "-c",
            RUNNER,
            "--question-stream",
            str(path / "q.html"),
            "--writer",
            str(old.FOLDER),
            "--dictionary",
            str(old.SHELF),
            "--emission",
            str(w),
            "--emission-sha256",
            pin,
            "--output",
            str(out),
        ]
        t = perf_counter()
        run = subprocess.run(args, capture_output=True, text=True, timeout=180)
        wall = perf_counter() - t
        if run.returncode:
            raise RuntimeError(run.stderr[-1400:])
        cost = json.loads(run.stdout.splitlines()[-1].removeprefix("RECEIPT "))
        assert cost["seconds"] <= wall
        info = read(out / "result.json")
        assert all(sha(out / name) == sig for name, sig in info["files"].items())
        assert info["subject"] == v["reference"] and info["page"]["visual"] == v["visit"]["source"]
        ans = info["answer"]
        image = unpack((out / "answer.html").read_bytes())
        assert image == Folio.read((out / "answer.png").read_bytes())
        pre = draft(image, ans["trace"]["emission"])
        assert pre == unpack((out / "draft.html").read_bytes())
        return dict(
            uid=uid,
            arm=k,
            answer=image.fingerprint,
            draft=pre.fingerprint,
            stop=ans["stop"],
            files=info["files"],
            process=wall,
            **cost,
        )


class Capture:
    def __init__(self, writers, rows):
        self.writers = writers
        self.rows = rows
        self.visits = []
        self.sample = {}
        self.counts = {k: Counter() for k in writers}
        self.mismatch = {k: Counter() for k in emit.ARMS}

    def __call__(self, page, captured, orig, actual):
        uid = len(self.visits)
        valid = captured.cells[0].nonzero().flatten().tolist()
        assert tuple(page.positions[j] for j in valid) == page.cells.cells
        variants = {}
        answers = {"original": orig}
        for k, w in self.writers.items():
            h = w.head
            g, s = h.logits(captured.state.float(), captured.source.float())
            (answers[k],) = captured.render([page], h)
            variants[k] = g[0], s[0][:, valid]
        assert answers["full"] == actual
        info = {}
        for k, z in answers.items():
            new = emit.raw.first.record.write(page, z)
            d = diff(new, self.rows[uid]["replies"][k])
            self.mismatch[k].update({name: int(v) for name, v in d.items() if name != "first"})
            info[k] = dict(answer=new["answer"], stop=new["stop"], difference=d)
        self.visits.append(info)
        for step, a in enumerate(orig.decisions.events):
            gate = float(variants["full"][0][step])
            for k, (g, s) in variants.items():
                b = answers[k].decisions.events[step]
                assert float(g[step]) == gate
                if a.verb != DRAW:
                    assert b == a
                    continue
                c = self.counts[k]
                c["draws"] += 1
                if not valid or gate <= 0:
                    assert b.verb == DRAW
                    c["keep"] += 1
                    continue
                j = max(range(len(valid)), key=s[step].tolist().__getitem__)
                assert b.verb == LIFT and b.begin == b.end == valid[j]
                full = actual.decisions.events[step]
                same = full.begin == b.begin
                alias = page.positions[full.begin] == page.positions[b.begin]
                c["lift"] += 1
                c["same_position"] += same
                c["same_ink"] += alias
                if not same:
                    why = "address_only" if alias else "changed_picture"
                    key = k + "_" + why
                    c[why] += 1
                    self.sample.setdefault(
                        key,
                        dict(
                            uid=uid,
                            step=step,
                            positions=[full.begin, b.begin],
                            images=[page.positions[i].digest for i in (full.begin, b.begin)],
                        ),
                    )


def main(pin):
    start = perf_counter()
    root = cpu()
    note = emit.BASE / "result.json"
    assert __debug__ and sha(ROOT / "protocol.md") == PLAN and sha(note) == pin and not RESULT.exists()
    policy = read(note)["policy"]
    methods = ("full", "distilled" if policy == "full" else policy)
    spec = emit.authenticated(PRED)
    hist, rows = previous(spec)
    docs = old.records(emit.EARLIER)
    assert all(
        x["question"] == r["question"] and x["page"] == r["page"]
        for (_, _, x), r in zip(docs, rows, strict=True)
    )
    weights = {k: old.restore(spec["bindings"]["training"]["controls"], k) for k in emit.prior.HEADS}
    for k, v in spec["bindings"]["projection"].items():
        weights[k] = (emit.fit.file(k), v)
    assert tuple(weights) == emit.HEADS
    print("pairs", hist["changed"], flush=True)
    cold = [cli(*docs[i][:2], k, weights, i) for i in (0, 2) for k in methods]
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
                if k in ("correction", "distilled")
                else (w.head.left, w.head.right)
            )
            reuse[k] = a.data_ptr() == first.data_ptr() and b.data_ptr() == second.data_ptr()
            assert reuse[k] == (k in ("shared", "correction", "distilled"))
        info = Capture(writers, rows)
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
                freeze=PRED,
                program={
                    f: sha(f)
                    for f in (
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
            historical=hist,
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
    main(sys.argv[1])
