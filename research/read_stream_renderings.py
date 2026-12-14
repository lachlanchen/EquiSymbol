"""Resolve only visually unique prints and, separately, reuse the frozen reader.

Each lookup is checked again through its original reader. Both readings
then see the same committed response. An exact atlas tie cannot be broken
by the unobserved centroid or a winning row in the renderer.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
from functools import lru_cache
from time import perf_counter
import sys

from radial import stream_written_page as pen
from research import stream_written_cases as plan, audit_stream_written_sources as sweep
from research import emit_stream_renderings as raw, read_stream_written_answers as prior
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

CODE = ("research/read_stream_renderings.py", "research/read_stream_written_answers.py")
CONTROL = "b3d774303cd9de8a3b94ad56f8b4b7fdde06a62e500d9b9681cda1a934bf9883"
READERS = ("reader", "unique")


def target(arm):
    return raw.folder(arm) / "interpretation.json"


def output(arm, suite):
    if suite not in raw.tasks(arm):
        raise ValueError("Invalid suite")
    return raw.directory(arm) / (suite + ".read.jsonl.gz")


def bindings(arm, pins):
    names = raw.STUDIES[raw.policy(arm)]
    if set(pins) != set(names):
        raise ValueError("Require every planned renderer before readout")
    return dict(
        arm=arm,
        pins=pins,
        predictions=pins[arm],
        control=CONTROL,
        sources=sweep.TRANSFER,
        code={k: sha(k) for k in CODE},
        display=prior.DISPLAY,
    )


def authorized(arm, pins, *, weights=False):
    bindings(arm, pins)
    for actor, pin in pins.items():
        if actor != arm:
            raw.live(actor, pin)
    return raw.live(arm, pins[arm], verify_weights=weights)


def dictionary(text, bank):
    grouped = defaultdict(list)
    if len(text) != len(set(text)):
        raise ValueError("Duplicate name")
    for name, row in zip(text, bank, strict=True):
        key = bytes(row)
        if len(key) != 256:
            raise ValueError("Bad print width")
        grouped[key].append(name)
    return dict(grouped)


def match(data, answer, bank, ledger, *, require):
    original = data["raw"]
    chars = list(original)
    cells = answer.cells.cells if answer is not None else ()
    low = 0
    for j, p in data["confidence"]:
        key = pen.read_bytes(cells[j])
        names = bank.get(key, [])
        if not names and require:
            raise ValueError("The promised drawing is outside the print alphabet")
        ledger["generated"] += 1
        ledger["white"] += int(not any(key))
        if len(names) == 1:
            chars[j] = names[0]
            ledger["unique"] += 1
            ledger["disagree"] += int(original[j] != names[0])
        else:
            ledger["alias" if names else "outside"] += 1
            low += 1
            chars[j] = "\ufffc"
        if not 0 <= p <= 1:
            raise ValueError("Unusable reader probability")
    if len(data["confidence"]) != data["emissions"]:
        raise ValueError("Missing reference reader")
    joined = "".join(chars)
    assert len(joined) == data["cells"]
    return dict(data, raw=joined, visible=joined, confidence=None, low=low)


def results(arm, suite, registry, source, reader, known, bank, events):
    def inspect(reply):
        a = prior.inspect(reply, reader, known)
        b = match(a, reply, bank, events, require=raw.policy(arm) == "feedback")
        return dict(reader=a, unique=b)

    queries = sweep.verify(suite, source.cases(suite, sweep.TRANSFER), registry)
    with closing(plan.app.library()) if suite == "search" else nullcontext() as shelf:
        parent = raw.first.saved(suite, registry)
        for q, item, ref in zip(queries, raw.saved(arm, suite, registry), parent, strict=True):
            if q.uid != item["uid"] or ref["uid"] != q.uid:
                raise ValueError("Different order")
            first = prior.recover(q, item["call"])
            primary = first
            visit = lookup = None
            if shelf is not None and first is not None:
                visit, follow = source.retrieve(q, first, reader, shelf)
                if visit != item["visit"] or (follow is None) != (item["continuation"] is None):
                    raise ValueError("Different lookup")
                if follow is not None:
                    primary = prior.recover(follow, item["continuation"])
                    lookup = inspect(first)
            views = inspect(primary)
            a = views["reader"]
            seq = item["continuation"] or item["call"]
            old = ref["continuation"] or ref["call"]
            assert a["hash"] == (seq or {}).get("answer")
            trace = (seq or {}).get("trace", [])
            exposed = any(e["verb"] == 1 and e["width"] >= 4 for e in trace[:-1])
            same = a["hash"] == (old or {}).get("answer")
            stop = (seq or {}).get("stop") == (old or {}).get("stop")
            events.update(
                rows=1,
                final_drawn=a["emissions"],
                lifted=a["lifted"],
                unnamed=len(a["images"]),
                uncertain=a["low"],
                actions=a["actions"],
                unchanged_pixels=int(same),
                unchanged_pixels_stop=int(same and stop),
                exact_records=int(item == ref),
                eligible=int(exposed),
            )
            events["end_" + a["stop"]] += 1
            if visit:
                events["lookup_" + visit["status"]] += 1
            yield dict(
                uid=q.uid,
                visit=visit,
                request=lookup,
                answer=views,
                exposed=exposed,
                identical=bool(same and stop),
            )


def authenticated(arm, pin):
    if not __debug__ or sha(target(arm)) != pin:
        raise ValueError("External readout receipt required")
    note = read(target(arm))
    b = note["bindings"]
    if b != bindings(arm, b["pins"]) or set(note["outputs"]) != set(raw.tasks(arm)):
        raise ValueError("Altered readout ledger")
    spec, registry = authorized(arm, b["pins"], weights=True)
    for name, entry in note["outputs"].items():
        if sha(output(arm, name)) != entry["sha256"] or len(registry[name]) != entry["counts"]["rows"]:
            raise ValueError("Incomplete visual readout")
    if note["model"] != spec["model"]:
        raise ValueError("Different actor")
    return note, registry


def responses(suite, record, registry, reader="reader"):
    if reader not in READERS:
        raise ValueError("Unknown reader")
    source = output(record["bindings"]["arm"], suite)
    iterator = load_rows(source, record["outputs"][suite]["sha256"])
    for row, case in zip(iterator, registry[suite], strict=True):
        assert row["uid"] == case["uid"]
        yield dict(
            uid=row["uid"],
            visit=row["visit"],
            request=None if row["request"] is None else row["request"][reader],
            answer=row["answer"][reader],
        )


def main(arm, *keys):
    start = perf_counter()
    root = cpu()
    pins = dict(zip(raw.STUDIES[raw.policy(arm)], keys, strict=True))
    spec, registry = authorized(arm, pins, weights=True)
    if target(arm).exists():
        raise FileExistsError(target(arm))
    prior.controls(CONTROL)
    bind = bindings(arm, pins)
    reader = pen.visual.Interpreter.load(spec["interpreter"])
    pages = plan.Sources()
    known = lru_cache(maxsize=16384)(pages.joint.known)
    text, ink = raw.painter.standard()
    bank = dictionary(text, ink.numpy())
    checks = {}
    for name in raw.tasks(arm):
        t = perf_counter()
        events = Counter()
        digest = save_rows(
            output(arm, name), results(arm, name, registry, pages, reader, known, bank, events)
        )
        assert events["rows"] == len(registry[name])
        assert events["unique"] + events["alias"] + events["outside"] == events["generated"]
        checks[name] = dict(sha256=digest, counts=dict(events), seconds=perf_counter() - t)
        print(name, events["rows"], round(perf_counter() - t, 2), flush=True)
    assert spec == authorized(arm, pins)[0] and bind == bindings(arm, pins)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        target(arm),
        dict(bindings=bind, outputs=checks, model=spec["model"], reader=reader.weights, cost=cost),
    )
    print(arm, sha(target(arm)), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
