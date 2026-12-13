"""Reopen the same handwriting, reading and chart requests with an eight-bit assistant."""

import os
import sys
import time
import torch
from radial.stream_compact_words import CARD, INT8, PackedWords, PackedAffinity
from radial.stream_affinity import joined
from radial.stream_unified import Model
from research import check_stream_affinity_single as single, grade_stream_affinity as panel
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import ROOT, EVIDENCE, read, write, sha
from research.stream_exam_kit import save_rows

PUBLIC = EVIDENCE / "portable" / "pictures"
PLAN = PUBLIC / "plan.md"
LOCAL = ROOT / "portable" / "pictures"
FREEZE = PUBLIC / "freeze.json"
TRIAL = PUBLIC / "probe.json"
FILES = {a: LOCAL / (a + ".jsonl.gz") for a in ("practice", "regression")}
REPEAT = LOCAL / "repeat.jsonl.gz"
run = panel.run
study = run.model
PINS = {
    PLAN: "2db85771724db7723cabdff8ed77f8f94dab48f542d399e40054197ad41658d5",
    panel.RESULT: "d73c2217e153871552fdef6035de794340abfb4124e3910497c2e7fed1e76b3a",
    run.CHECK: "7cfde19e2c68a6bb6346ec9a9e8e2b93e691147d953e5392d5e9661edc8ea2ca",
    single.RESULT: "7bfc55cf7f5c24731ddbf4a808b81b6acb626cf4ef8c1b91d83861c2fa14f641",
    EVIDENCE
    / "portable"
    / "decision.json": "43b1f1ed353ab2c67811a05b69d10b1936ad48227acaaaf6a645981578a8a63b",
    CARD: INT8,
}
SOURCES = (
    "radial/stream_compact_words.py",
    "radial/stream_affinity.py",
    "radial/stream_small.py",
    "radial/stream_precision.py",
    "radial/stream_causal.py",
    "radial/cpu/stream_dot.cpp",
    "radial/cpu/stream_causal.cpp",
    "radial/stream_interleaved.py",
    "radial/stream_mix_decode.py",
    "radial/stream_mixed_writer.py",
    "radial/stream_local_words.py",
    "research/check_stream_affinity_single.py",
    "research/emit_stream_packed_words.py",
    "research/grade_stream_packed_words.py",
    "research/grade_stream_affinity.py",
    "research/grade_stream_practice.py",
    "research/grade_stream_interleaved.py",
)


def check(plan):
    if not __debug__ or plan != PINS[PLAN] or any(sha(k) != v for k, v in PINS.items()):
        raise ValueError("Source or registration changed")
    if not read(panel.RESULT)["eligible"] or read(PUBLIC.parent / "decision.json")["selected"] != "int8":
        raise ValueError("Expected the two accepted parents")
    h, rt, _ = panel.close(PINS[run.CHECK])
    if sha(panel.LEDGER) != read(panel.RESULT)["ledger"]:
        raise ValueError("Changed comparison")
    return rt, dict(
        files={str(k): sha(k) for k in (*PINS.keys(), *SOURCES)},
        ledger=sha(panel.LEDGER),
        parameters=h["pins"],
    )


def load():
    return Model.load(CARD, expected=INT8, device="cpu", basis="int8", with_shelf=False)


@torch.inference_mode()
def probe(plan):
    root = cpu()
    t = time.perf_counter()
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    _, pins = check(plan)
    _, images, _ = single.load(single.PANEL)
    agent, card = load()
    try:
        compact = PackedWords.attach(agent, card)
        aff = PackedAffinity.attach(agent, card)
        d = agent.model._session
        # A lookup across every rank boundary and both projections.
        tokens = torch.tensor([[0, 1, 2049, 4095, 4096, 4097, 16366, 16367, 16368, 16383]])
        tab = aff.decoder.table
        x = torch.nn.functional.embedding(tokens, tab)
        if not torch.equal(x, d.embed(tokens)) or not torch.equal(
            torch.nn.functional.linear(x, tab[: study.END + 1]), d.readout(x)[..., : study.END + 1]
        ):
            raise ValueError("Inconsistent dictionary view")
        answer = agent.native(agent.see("Tell me about the weather in spring."), limit=48, wire=False)
        transcript = answer.visual
        replica, _ = agent.joint.transfer(transcript)
        if not len(transcript) or replica.cells.fingerprint != transcript.fingerprint:
            raise ValueError("Return path failed")
        from radial.stream_exchange import dumps, loads
        from radial.stream_folio import Folio

        water = agent.joint.alphabet.spelling.render("形𐎀A𰻞".encode())
        novel = Folio((images[0].anonymous(),))
        joined = Folio((*water.cells, *novel.cells))
        coded = dumps(agent.joint.encode(joined))
        opened = agent.joint.read(loads(coded, agent.joint)).cells
        if joined.fingerprint != opened.fingerprint:
            raise ValueError("Changed intermediate")
        lone = [single.audit(agent, compact, aff, g, False) for g in images[:32]]
        invisible = single.audit(agent, compact, aff, images[0], True)
        if not all(r["ended"] and r["only"] for r in lone):
            raise ValueError("Singleton check failed")
        local = save_rows(LOCAL / "lone.jsonl.gz", lone + [invisible])
    finally:
        agent.close()
    write(
        TRIAL,
        dict(
            plan=plan,
            pins=pins,
            archive=local,
            mixture=joined.fingerprint,
            sentence=dict(glyphs=len(transcript), sha=transcript.fingerprint),
            singleton=len(lone),
            cost=receipt(root, t),
        ),
    )
    print("verified", sha(TRIAL))


def decode(w, subset, a, b):
    bench = study.FieldComparison(w.decoder.adapter)
    head = study.Decoder(w.decoder.net, bench, w.decoder.table)
    wire = study.Feedback()
    p = joined(subset, head.device, a, b)
    answers = head.generate(p, study.LIMIT, field=True, wire=wire)
    if wire.count != sum(map(len, answers)):
        raise ArithmeticError("Feedback count mismatch")
    return list(zip(answers, bench.pop(answers), strict=True))


@torch.inference_mode()
def emit(plan, probe_sha):
    root = cpu()
    t = time.perf_counter()
    if FREEZE.exists() or sha(TRIAL) != probe_sha:
        raise ValueError("Existing or unverified release")
    m, lock = check(plan)
    _, _, _, panels = run.cohorts(m)
    if read(TRIAL)["pins"] != lock:
        raise ValueError("Changed executable")
    agent, card = load()
    reports = {}
    repeats = []
    files = {}
    try:
        w = PackedAffinity.attach(agent, card)
        for branch, (drawings, items) in panels.items():
            path = FILES[branch]
            if path.exists():
                raise FileExistsError(path)
            start = time.perf_counter()
            a = run.first.descriptor(w.reader.model, drawings)
            b = run.first.descriptor(w.metric, drawings)
            records = study.prepare(items, "visual")
            ready = time.perf_counter()
            rows = [None] * len(records)
            for it, ids in enumerate(study.batches(records), 1):
                subset = [records[j] for j in ids]
                result = decode(w, subset, a, b)
                for j, (acts, errors) in zip(ids, result, strict=True):
                    rows[j] = dict(
                        id=j, actions=list(acts), stop=study.reference_stop(acts), basis=errors
                    )
                if it == 1 or not it % 10:
                    print(branch, it, len(items), round(time.perf_counter() - t, 2), flush=True)
            files[branch] = save_rows(path, rows)
            stop = time.perf_counter()
            for i in range(32):
                t0 = time.perf_counter()
                [(acts, errors)] = decode(w, [records[i]], a, b)
                repeats.append(
                    dict(
                        part=branch,
                        id=i,
                        actions=list(acts),
                        stop=study.reference_stop(acts),
                        basis=errors,
                        seconds=time.perf_counter() - t0,
                    )
                )
            reports[branch] = dict(
                describe=ready - start,
                batch=stop - ready,
                n=len(records),
                batches=it,
                active=sum(len(r["actions"]) for r in rows),
            )
    finally:
        agent.close()
    archive = save_rows(REPEAT, repeats)
    if check(plan)[1] != lock:
        raise ValueError("Source changed")
    budget = receipt(root, t)
    if budget["seconds"] >= 10800 or budget["swap_bytes"]:
        raise ValueError("Over budget")
    write(
        FREEZE,
        dict(
            plan=plan,
            pins=lock,
            probe=probe_sha,
            invocation=os.environ["INVOCATION_ID"],
            activity=reports,
            files=files,
            repeats=archive,
            resources=budget,
        ),
    )
    print("frozen", sha(FREEZE), budget)


if __name__ == "__main__":
    {"probe": probe, "emit": emit}[sys.argv[1]](*sys.argv[2:])
