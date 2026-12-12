"""Replay automatic vertical input through Model.see and require the same proposed pixels."""

from collections import Counter
from pathlib import Path
import sys
import time

from radial.stream_old_print import OldPrint
from radial.stream_unified import Model, IDENTITY
from radial.stream_vision import image_from
from radial.stream_actions import Alphabet
from radial.stream_tape import Joint
from radial.stream_exchange import dumps, loads
from research.check_stream_ancient_camera import CARD, BASE, OPTICS
from research.grade_stream_columns import (
    RESULT,
    only_transcripts,
    compare,
    checked,
    sha,
    write,
    cpu,
    receipt,
    save_rows,
    key,
    verify_selection,
    inputs,
    ROSTER,
)
from research.emit_stream_typebank import audit
from research.train_stream_typebank import FIT, PINS
from research.stream_print_bank import PROOF, PUBLIC
from research.calibrate_stream_book_script import ROOT, TEMP, checked_choice, setup
from research.check_stream_book_script import RESULT as ROUTING

HISTORY = "0fb43b836e5da300b86eacb46f8b808ca34ef3547f77ee5263df25baac72014f"
SELECTION = "9127ff34b7072a5f84adc29dbdfd7db65b5a3c978fa19e219d514e41bc4eca9d"
OUT = ROOT / "camera.json"


def bindings():
    return {
        str(p): sha(p)
        for p in (
            ROOT / "combined.md",
            Path(__file__).relative_to(Path.cwd()),
            "radial/stream_old_print.py",
            "radial/stream_print_columns.py",
            "radial/stream_single_ctc.py",
            "radial/stream_typebank.py",
            "radial/stream_unified.py",
            "radial/stream_column_vote.py",
            "radial/stream_column_gate.py",
            "radial/stream_capture.py",
            "radial/stream_book_camera.py",
            "radial/stream_tape.py",
            "research/grade_stream_columns.py",
            "research/grade_stream_typebank.py",
        )
    }


def choice(camera, examples):
    if not camera["preservation"]["passed"]:
        return None
    if examples["available"]:
        return "reference"
    return "line" if camera["adopt"] else None


def mount(old, typed, reader):
    baseline = checked(RESULT, old)
    variant = checked(PUBLIC / "result.json", typed)
    layout = checked(ROUTING, HISTORY)
    assert (
        variant["matched"] == old
        and layout["qualified_for_readback"]
        and all(layout["decisions"].values())
    )
    policy = verify_selection(SELECTION)
    assert policy["optics"] == OPTICS and policy["best"] == baseline["best"]
    engine = choice(baseline, variant)
    if not engine:
        return None
    cutoff = checked_choice(layout["choice"])
    route = setup(reader)
    result = dict(
        version="vertical/1",
        weights=policy["weights"],
        policy=policy["policies"][policy["best"]],
        level=route.level,
        direction=route.direction,
        fraction=cutoff,
        engine=engine,
    )
    proof, recalled, prior = audit(variant["projection"])
    assert proof["columns"] == baseline["freeze"]
    if engine == "reference":
        bank = checked(FIT, proof["fit"])
        assert variant["method"] == proof["mode"]
        result["reference"] = dict(
            encoder=bank["state"],
            means=bank["means"],
            mode=proof["mode"],
            symbols=checked(PROOF, PINS)["files"]["names.txt"],
        )
    return result, prior, recalled, baseline["freeze"]


def inspect(agent, partner, raw, item, ref, plan):
    t = time.perf_counter()
    try:
        q = agent.see(raw)
    except ValueError as e:
        return dict(text="", kind="error", error=str(e), duration=time.perf_counter() - t)
    elapsed = time.perf_counter() - t
    c = q.seen
    folio = c.folio
    c.verify()
    assert q.carriers[0]["sha256"] == folio.fingerprint
    wires = {}
    for name, h in (("partner", partner), ("native", agent.joint)):
        tape = h.encode(folio)
        blob = dumps(tape)
        z = h.read(loads(blob, h))
        assert z.cells.fingerprint == folio.fingerprint
        wires[name] = dict(
            bank=tape.bank_hash, glyphs=len(tape.bank), bytes=len(blob), actions=len(z.addresses)
        )
    if c.kind == "columns":
        assert not item["deferred"]
        expected = (
            item["columns"]["text"]
            if plan["engine"] == "line"
            else ref["answers"][plan["reference"]["mode"]]["words"]
        )
        assert c.view.text == expected == folio.project(suggestions=True)
        assert item["images"] == folio.fingerprint and len(folio) > 0
        page = image_from(raw)
        for g, x in zip(folio.cells, item["attributes"], strict=True):
            assert g.line == x["line"] and tuple(x["box"]) == g.box
            assert g.rgba == page.crop(g.box).convert("RGBA").tobytes()
    return dict(
        kind=c.kind,
        text=c.view.text,
        sha=key(c.view.text),
        pixels=folio.fingerprint,
        n=len(folio),
        wires=wires,
        error=None,
        duration=elapsed,
    )


def run(old, typed):
    start = time.perf_counter()
    cg = cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    base = dict(
        camera=old,
        examples=typed,
        routing=HISTORY,
        selection=SELECTION,
        model=BASE,
        optics=OPTICS,
        chart=IDENTITY,
        bindings=bindings(),
    )
    agent = Model.load(CARD, expected=BASE, with_shelf=False, books=True)[0]
    try:
        material = mount(old, typed, agent.model.camera.reader)
        if not material:
            write(
                OUT,
                dict(
                    **base, eligible=False, reason="No qualified reading", resources=receipt(cg, start)
                ),
            )
            print("retaining previous reader", sha(OUT))
            return
        plan, prior, recalled, source = material
        layer = OldPrint.restore(agent.model.camera.reader, plan)
        OldPrint.install(agent, layer)
        partner = Joint(Alphabet.qwen(agent.joint.alphabet.spelling))
        rows = []
        first = {}
        counts = Counter()
        for (case, raw), item, reference in zip(inputs(ROSTER, "test"), prior, recalled, strict=True):
            assert case["image"] == item["image"] == reference["image"]
            trial = inspect(agent, partner, raw, item, reference, plan)
            counts[trial["kind"]] += 1
            first.setdefault("read" if trial["kind"] == "columns" else "deferred", case["ordinal"])
            rows.append(
                dict(
                    image=case["image"],
                    group=case["group"],
                    ordinal=case["ordinal"],
                    old=item["old"],
                    columns=trial,
                )
            )
            if not len(rows) % 12:
                print(len(rows), counts, round(time.perf_counter() - start, 2), flush=True)
    finally:
        agent.close()
    saved = save_rows(TEMP / "camera.jsonl.gz", rows)
    grades, report = compare(rows, [s for _, s in only_transcripts(source)])
    ok = counts["columns"] > 0 and all(r["ci"][0] > 0 for r in report["tests"].values())
    times = sum(r["columns"]["duration"] for r in rows)
    cells = sum(r["columns"]["n"] for r in rows if r["columns"]["kind"] == "columns")
    assert base["bindings"] == bindings() and len(rows) == 96
    write(
        OUT,
        dict(
            **base,
            plan=plan,
            eligible=ok,
            counts=dict(counts),
            preserved=cells,
            first_branches=first,
            rows=saved,
            metrics=report,
            seconds=times,
            scores=save_rows(TEMP / "camera-grades.jsonl.gz", grades),
            resources=receipt(cg, start),
        ),
    )
    print(sha(OUT), ok, counts, cells, report["tests"])


if __name__ == "__main__":
    run(*sys.argv[1:])
