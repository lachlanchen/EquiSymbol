"""Time the online route, then check all answers before allowing evaluation."""

from collections import Counter
import sys
from time import perf_counter

import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reconsider as m
from . import study as s, source, collect
from .study import c

SAMPLE = 64


def replay_input(item, raw, r):
    if r["input"] != s.identity(item):
        raise ValueError("Roster mismatch")
    im = collect.original(item, raw)
    try:
        q = m.printed(item["question"])
    except ValueError:
        assert r["error"]
        return im, None
    if r["error"]:
        return im, None
    if (
        collect.unpack(r["print"]) != collect.png(q)
        or m.ink.visual_hash(q) != r["printed"]
    ):
        raise ValueError("Reprint changed")
    return im, q


def agrees(observed, emitted):
    # Python tuples in memory become arrays on disk.
    return s.code(observed.record()) == s.code(
        emitted["answer"]
    ) and observed.displayed.payload == collect.unpack(emitted["packet"])


def control(r):
    return {k: x for k, x in r.items() if not k.endswith("_s")}


def check_pair(reader, policy, r, page, question, i):
    log = dict(index=i, question=r["input"])
    if question is None:
        log.update(error=True)
        return log
    for label in ["full", "detail"] if i % 2 == 0 else ["detail", "full"]:
        start = m.clock()
        if label == "full":
            shot, answers = reader.read(page, question, policy=policy)
            t = m.clock() - start
            d = shot["choice"]
            expected = ["first"] + ([d["action"]] if d["action"] != "first" else [])
            seen = list(answers)
            out = dict(
                views=seen,
                action=d["action"],
                accept=d["accept"],
                final=d["final"],
                choice=control(d) == control(r["choices"]["full"]),
                bounds=(shot["crop"], shot["box"]) == (r["crop"], r["box"]),
                decisions=expected == seen
                and all(agrees(a, r[k]) for k, a in answers.items()),
                answer=agrees(answers[d["final"]], r[r["choices"]["full"]["final"]]),
            )
        else:
            ans = reader.direct(page, question)
            t = m.clock() - start
            out = dict(answer=agrees(ans.answer, r["detail"]))
        out.update(seconds=t)
        log[label] = out
    return log


def timings(rows):
    active = [r for r in rows if not r.get("error")]
    assert active
    return dict(
        n=len(rows),
        usable=len(active),
        matched={
            k: sum(int(r["full"][k]) for r in active)
            for k in ("choice", "bounds", "decisions", "answer")
        },
        detailed_matched=sum(int(r["detail"]["answer"]) for r in active),
        route=dict(Counter(r["full"]["action"] for r in active)),
        times={
            k: dict(
                total_s=sum(r[k]["seconds"] for r in active),
                first=active[0][k]["seconds"],
                median_s=float(np.median([r[k]["seconds"] for r in active])),
                p95_s=float(np.percentile([r[k]["seconds"] for r in active], 95)),
            )
            for k in ("full", "detail")
        },
    )


def rows_for(tag, record):
    inputs = source.load(tag, source.evidence(record["population"]))
    return inputs, s.records("read", tag, record, inputs)


def get(read):
    rec = s.read("read", read)
    fit = s.read("fit", rec["prior"])
    if rec["population"] != fit["population"]:
        raise ValueError("Keys changed")
    models = s.models(fit)
    return rec, models, rec["bindings"] | c.pins([s.R / "verify.py", s.path("read")])


def online(t, previous):
    record, models, b = get(previous)
    seconds = {}
    summary = {}
    files = {}
    with collect.writer.opened(seconds, s.INK) as base:
        reader = m.Reader.restore(base)
        for tag in s.HELD:
            inputs, rows = rows_for(tag, record)
            output = []
            for i, (item, raw) in enumerate(collect.photographs(inputs[:SAMPLE])):
                r = next(rows)
                page, question = replay_input(item, raw, r)
                output.append(check_pair(reader, models["full"], r, page, question, i))
            assert len(output) == SAMPLE and [x["question"] for x in output] == list(
                map(s.identity, inputs[:SAMPLE])
            )
            summary[tag] = timings(output)
            files[tag] = c.rows(s.W / ("online-" + tag + ".jsonl.gz"), output)
            print(tag, summary[tag], flush=True)
        del reader
    s.save(t, "online", b, read=previous, gpu=seconds, counts=summary, files=files)


def check_mark(data):
    item = data["answer"]
    strip = Carrier.receive(lexicon(), collect.unpack(data["packet"]))
    if (
        strip.corrections
        or strip.ink.fingerprint != item["visible"]
        or len(strip.ink) != item["size"]
        or len(strip.unidentified) != item["anonymous"]
    ):
        raise ValueError("Visible answer changed")
    if item["text"] is not None and (
        strip.unidentified or "".join(strip.characters) != item["text"]
    ):
        raise ValueError("Transcription does not follow from marks")
    moves = item["feedback"]
    if (
        len(moves) != len(data["path"])
        or len(moves) != len(item["boundaries"])
        or not (1 <= len(moves) <= 32)
    ):
        raise ValueError("Wrong path")
    stopped = item["stop"] in ("stop", "close")
    assert stopped == (moves[-1] in m.surface.STOPS)
    assert item["valid"] == (stopped and item["text"] is not None)
    assert len(moves) == 32 or stopped
    assert all(0 <= u < m.surface.CONTENT for u in moves[:-1])
    assert sum(x[1] for x in item["boundaries"]) == item["shapes"]
    assert np.isfinite(data["path"]).all() and data["reading_s"] > 0
    return item["visible"]


def check_one(r, models):
    if r["error"] is not None:
        if any(k in r for k in (*m.VIEWS, "choices")):
            raise AssertionError("Partial output marked as missing")
        return
    for k in m.VIEWS:
        data = r[k]
        check_mark(data)
        assert (
            data["grids"][-1] == r["first"]["grids"][-1]
            and data["sites"] <= m.prompt.MAX_PREFIX
        )
        if k == "local":
            assert (
                data["grids"][0] == r["first"]["grids"][0] and len(data["grids"]) == 3
            )
        else:
            assert len(data["grids"]) == 2
        sizes = [u * v for u, v in data["grids"]]
        assert sizes[0] <= (2048 if k == "detail" else 512) and sizes[-1] <= 384
        if k == "local":
            assert sizes[1] <= 512
        assert data["decisions"][:2] == [
            float(len(data["path"])),
            float(data["answer"]["size"]),
        ]
    if not set(r["choices"]) == set(s.PREDICT):
        raise ValueError("Incomplete policies")
    for k, p in models.items():
        choice = m.confirm(r, m.benefit(r, p, k), p, k)
        if control(choice) != control(r["choices"][k]):
            raise ValueError("Invalid control")
    if any(r[k]["blank"] != r["first"]["blank"] for k in s.policy.ACTIONS):
        raise ValueError("Blank answer changed evidence")
    assert all(
        r[k] >= 0 for k in ("observe_s", "question_s", "total_s", "preparation_s")
    )


def closure(record, models, tag):
    items, rows = rows_for(tag, record)
    before = perf_counter()
    n = bad = 0
    signatures = []
    for (item, raw), r in zip(collect.photographs(items), rows, strict=True):
        replay_input(item, raw, r)
        check_one(r, models)
        signatures.append(s.code(r))
        n += 1
        bad += int(bool(r["error"]))
    assert n == len(items) and n == record["counts"][tag]["n"]
    print(tag, n, bad, flush=True)
    return dict(
        n=n,
        pages=len(set(x["rgb"] for x in items)),
        failed=bad,
        packets=3 * (n - bad),
        digest=s.code(signatures),
        s=perf_counter() - before,
    )


def sealed(t, previous):
    on = s.read("online", previous)
    rec, models, b = get(on["read"])
    b.update(c.pins([s.path("online")]))
    for tag in s.HELD:
        rows = list(c.consume(s.W / ("online-" + tag + ".jsonl.gz"), on["files"][tag]))
        if timings(rows) != on["counts"][tag]:
            raise ValueError("Timing ledger changed")
    scores = {tag: closure(rec, models, tag) for tag in s.HELD}
    if [scores[k]["n"] for k in s.HELD] != [5000, 1400, 600]:
        raise ValueError("Unexpected population")
    s.save(
        t,
        "sealed",
        b,
        online=previous,
        read=on["read"],
        parts=rec["parts"],
        fit=rec["prior"],
        checks=scores,
        population=rec["population"],
    )


def main(stage, previous):
    if stage not in ("online", "sealed"):
        raise KeyError(stage)
    t = s.start(stage, stage == "online")
    (online if stage == "online" else sealed)(t, previous)


if __name__ == "__main__":
    main(*sys.argv[1:])
