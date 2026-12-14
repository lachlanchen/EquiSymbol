"""Recover names only after the physical replies have been committed.

This stage uses the same CPU interpreter as the public writer. It has no
reader for the supervised questions' answer keys.
"""

from __future__ import annotations

from collections import Counter
from contextlib import closing, nullcontext
from functools import lru_cache
from time import perf_counter
import sys

from radial import stream_written_page as paint, stream_written_log as log
from research import stream_written_cases as plan, audit_stream_written_sources as sweep
from research import emit_stream_written_answers as raw, emit_stream_written_controls as earlier
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

RECEIPT = plan.PUBLIC / "interpretation.json"
CODE = ("research/read_stream_written_answers.py", "research/emit_stream_written_controls.py")
DISPLAY = 0.8


def output(suite):
    if suite not in plan.SUITES:
        raise ValueError("Unknown collection")
    return plan.FOLDER / (suite + ".read.jsonl.gz")


def controls(pin):
    bundle = earlier.authenticated(pin)
    if len(bundle["assistant"]) != 4 * len(read(plan.transfer.STUDY)["cases"]):
        raise ValueError("Missing language outputs")
    return read(earlier.SIGN)["arms"]


def inputs(pin, other):
    controls(other)
    return dict(
        predictions=pin,
        controls=other,
        sources=sweep.TRANSFER,
        code={x: sha(x) for x in CODE},
        display=DISPLAY,
    )


def inspect(answer, reader, known):
    if answer is None:
        return dict(
            stop="capacity",
            valid=False,
            actions=0,
            raw="",
            images=[],
            confidence=[],
            cells=0,
            low=0,
            positions=[],
            controls=[],
            visible="",
            emissions=0,
            lifted=0,
            hash=None,
        )
    names = paint.interpret(answer, reader, known=known)
    ink = answer.cells
    lifted = []
    pictures = []
    probabilities = []
    for j, (a, b, c, g) in enumerate(
        zip(names.names, names.probabilities, names.routes, ink.cells, strict=True)
    ):
        if c == "original":
            assert known(g) is None and a is None and b is None
            lifted.append(j)
            pictures.append(g.digest)
        elif c == "typed":
            assert known(g) == a and a is not None and b is None
        else:
            assert c == "interpreted" and a is not None and 0 <= b <= 1
            probabilities.append([j, b])
    meta = [k for k in answer.parts if isinstance(k, int)]
    uncertain = sum(v < DISPLAY for _, v in probabilities)
    text = names.project(minimum=0)
    assert len(text) == len(ink)
    return dict(
        stop=answer.stop,
        valid=not meta,
        actions=len(answer.decisions.events),
        raw=text,
        images=pictures,
        confidence=probabilities,
        cells=len(ink),
        low=uncertain,
        positions=lifted,
        controls=meta,
        visible=names.project(minimum=DISPLAY),
        emissions=len(probabilities),
        lifted=len(ink) - len(probabilities),
        hash=ink.fingerprint,
    )


def source_items(suite, registry, source):
    gen = sweep.verify(suite, source.cases(suite, sweep.TRANSFER), registry)
    return zip(gen, raw.saved(suite, registry), strict=True)


def recover(question, committed):
    if committed is None:
        assert question.page is None
        return
    reply = log.read(question.page, committed)
    if (
        len(reply.decisions.events) > question.limit
        or reply.stop == "limit"
        and len(reply.decisions.events) != question.limit
    ):
        raise ValueError("Premature limit or late stopping")
    return reply


def results(suite, registry, source, reader, known, events):
    with closing(plan.app.library()) if suite == "search" else nullcontext() as shelf:
        for q, raw_item in source_items(suite, registry, source):
            first = recover(q, raw_item["call"])
            primary = first
            visit = None
            lookup = None
            if shelf is not None and first is not None:
                visit, follow = source.retrieve(q, first, reader, shelf)
                if visit != raw_item["visit"]:
                    raise ValueError("Different library entry")
                if follow is not None:
                    primary = recover(follow, raw_item["continuation"])
                    lookup = inspect(first, reader, known)
            data = inspect(primary, reader, known)
            events.update(
                rows=1,
                emissions=data["emissions"],
                low=data["low"],
                cells=data["cells"],
                lifted=data["lifted"],
                unnamed=len(data["images"]),
                actions=data["actions"],
                controls=int(bool(data["controls"])),
                ambiguous=int(data["low"] > 0),
            )
            events["end_" + data["stop"]] += 1
            if visit:
                events[visit["status"]] += 1
            yield dict(uid=q.uid, visit=visit, request=lookup, answer=data)


def authenticated(pin):
    if not __debug__ or sha(RECEIPT) != pin:
        raise ValueError("Independent interpreter receipt required")
    result = read(RECEIPT)
    binding = result["bindings"]
    if binding != inputs(binding["predictions"], binding["controls"]) or set(result["outputs"]) != set(
        plan.SUITES
    ):
        raise ValueError("Modified reading")
    _, registry = raw.live(binding["predictions"])
    for key, entry in result["outputs"].items():
        if sha(output(key)) != entry["sha256"] or len(registry[key]) != entry["counts"]["rows"]:
            raise ValueError("Missing visual-to-text outputs")
    return result, registry


def responses(suite, receipt, registry):
    for r, k in zip(
        load_rows(output(suite), receipt["outputs"][suite]["sha256"]), registry[suite], strict=True
    ):
        if r["uid"] != k["uid"]:
            raise ValueError("Lost correspondence")
        yield r


def main(writer_pin, control_pin):
    start = perf_counter()
    root = cpu()
    bindings = inputs(writer_pin, control_pin)
    config, registry = raw.live(writer_pin, verify_weights=True)
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    reader = paint.visual.Interpreter.load(config["interpreter"])
    src = plan.Sources()
    known = lru_cache(maxsize=16384)(src.joint.known)
    checks = {}
    for name in plan.SUITES:
        t = perf_counter()
        seen = Counter()
        digest = save_rows(output(name), results(name, registry, src, reader, known, seen))
        assert seen["rows"] == len(registry[name])
        checks[name] = dict(sha256=digest, counts=dict(seen), seconds=perf_counter() - t)
        print(name, dict(seen), round(perf_counter() - t, 2), flush=True)
    assert config == raw.live(writer_pin)[0] and inputs(writer_pin, control_pin) == bindings
    report = dict(bindings=bindings, outputs=checks, weights=reader.weights, cost=receipt(root, start))
    assert not report["cost"]["swap_bytes"] and report["cost"]["seconds"] < 5400
    write(RECEIPT, report)
    print("Interpreted complete responses", sha(RECEIPT), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
