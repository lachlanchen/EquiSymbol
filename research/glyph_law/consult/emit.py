"""Freeze visual decisions before pairing them with roles, visits or answers."""

from collections import Counter
from functools import lru_cache
import math
import sys
from time import perf_counter

import torch

from equisymbol import decide as d
from research import audit_stream_written_sources as sweep
from research import stream_written_cases as cases
from research.glyph_law import emit as original, inputs as src
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import corpus as c, fit

FREEZE = c.PUBLIC / "freeze.json"
LEDGER = c.LOCAL / "calls.jsonl.gz"
CODE = (
    "research/glyph_law/consult/emit.py",
    "research/glyph_law/emit.py",
    "research/glyph_law/reserve.py",
    "research/emit_ilm_external.py",
    "research/stream_written_cases.py",
    "research/audit_stream_written_sources.py",
)
TOTAL = dict(search=1024, translations=2048, numbers=1280, mgsm=500)


def panels(pin, source):
    for i, (row, q) in enumerate(c.roster(pin, "check", source)):
        yield "check", str(i), q
    reg = original.roster("retention")
    for i, z in enumerate(sweep.verify("search", source.illustrations(True), reg)):
        assert z.uid == str(i) and z.length == len(z.page.cells) + 4
        yield "search", z.uid, z.page.cells
    for r in original.roster("translations")["translations"]:
        z = original.external.page(r)
        assert z.uid == r["id"] and z.length == len(z.page.cells) + 4
        assert z.page.cells.fingerprint == source.paper(r["prompt"]).fingerprint
        yield "translations", z.uid, z.page.cells
    for z, r in zip(sweep.verify("exam", source.exams(False), reg), cases.exam_rows(), strict=True):
        if r["task"] in ("numbers", "mgsm"):
            assert z.uid == str(r["id"]) and z.length == len(z.page.cells) + 4
            yield r["task"], z.uid, z.page.cells


class Run:
    def __init__(self, gate, folded):
        self.reader = gate.reader
        self.gate = gate
        self.weights = [
            torch.tensor(folded[name], dtype=torch.double, device=gate.reader.device)
            for name in d.FEATURES
        ]
        self.paint = lru_cache(maxsize=65536)(d.picture)
        self.reverse = 0
        self.worst = 0.0
        self.tested = Counter()

    def state(self, q):
        return d.observe(self.reader, *d.pixels([q], self.reader.device, cell=self.paint))

    def values(self, state):
        return {
            k: float((x[0] * w[:-1]).sum() + w[-1])
            for k, x, w in zip(d.FEATURES, state.summaries(controls=True), self.weights, strict=True)
        }

    @torch.inference_mode()
    def predict(self, task, question):
        if not len(question):
            raise ValueError("Missing question")
        q = question.strip_labels()
        ref = None
        scores = None
        if len(q) <= d.LIMIT:
            state = self.state(q)
            scores = self.values(state)
            assert all(map(math.isfinite, scores.values()))
            if task == "search" or scores["context"] > 0:
                ref = d.reference(q, d.table(self.reader, state)[0])
            if self.tested[task] < 128:
                back = self.values(self.state(d.Folio(q.cells[::-1])))
                for k in ("bag", "length"):
                    self.worst = max(self.worst, abs(back[k] - scores[k]))
                    assert (back[k] > 0) == (scores[k] > 0) and self.worst < 1e-8
                self.reverse += 1
        if self.tested[task] < 128:
            expected = d.Choice(
                None if scores is None else scores["context"],
                ref if scores is not None and scores["context"] > 0 else None,
            )
            assert self.gate.decide(question).record() == expected.record()
            self.tested[task] += 1
        return scores, ref.record() if task == "search" and ref is not None else None


def generate(run, pin, source, stats):
    counts = Counter()
    ids = set()
    for task, uid, q in panels(pin, source):
        if (task, uid) in ids:
            raise ValueError("Repeated question ID")
        ids.add((task, uid))
        scores, ref = run.predict(task, q)
        yield dict(task=task, uid=uid, surface=q.fingerprint, width=len(q), scores=scores, pointer=ref)
        counts[task] += 1
        if counts[task] % 1024 == 0:
            print(task, counts[task], flush=True)
    assert counts == dict(TOTAL, check=read(c.CORPUS)["counts"]["check"]["questions"])
    stats.update(counts)


def binding(pin):
    frame, weights = fit.pinned(pin)
    return dict(
        fit=pin,
        corpus=frame["corpus"],
        protocol=c.PROTOCOL,
        weights=frame["weights"],
        selection=original.SELECTION,
        translations=src.PANEL,
        exams=cases.EXAMS,
        code={f: sha(f) for f in CODE},
    ), weights


def frozen(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Require the external joint decision digest")
    f = read(FREEZE)
    assert f["bindings"] == binding(f["bindings"]["fit"])[0]
    rows = list(load_rows(LEDGER, f["ledger"]))
    assert (
        f["counts"]
        == Counter(r["task"] for r in rows)
        == dict(TOTAL, check=read(c.CORPUS)["counts"]["check"]["questions"])
    )
    assert len(rows) == len(set((r["task"], r["uid"]) for r in rows))
    assert all((r["scores"] is None) == (r["width"] > d.LIMIT) for r in rows)
    assert all(
        (r["pointer"] is not None) == (r["task"] == "search" and r["width"] <= d.LIMIT) for r in rows
    )
    return f, rows


def main(pin):
    start = perf_counter()
    cap = src.bounds(8, False)
    if FREEZE.exists() or LEDGER.exists():
        raise FileExistsError("Preserve earlier decisions")
    bind, w = binding(pin)
    run = Run(d.Gate.load(fit.WEIGHTS, bind["weights"]), w)
    counts = {}
    ledger = save_rows(LEDGER, generate(run, bind["corpus"], cases.Sources(), counts))
    cost = src.receipt(cap, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        FREEZE,
        dict(
            bindings=bind,
            counts=counts,
            ledger=ledger,
            public_gate=run.tested,
            reversals=run.reverse,
            largest_error=run.worst,
            usage=cost,
        ),
    )
    frozen(sha(FREEZE))
    print("terminal", sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
