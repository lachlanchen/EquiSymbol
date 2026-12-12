"""Rebuild displayed answers from the two alphabets and audit regression by source."""

from __future__ import annotations
import sys
import time
import resource
from collections import defaultdict

from research import emit_stream_affinity as run, grade_stream_practice as old
from research.stream_legend import sha, write, read
from research.stream_exam_kit import load_rows, save_rows
from radial.stream_folio import Folio

RESULT = run.PUBLIC / "result.json"
LEDGER = run.LOCAL / "comparison.jsonl.gz"


def close(pin):
    if not pin or sha(run.CHECK) != pin:
        raise ValueError("Need the complete frozen predictions")
    h = read(run.CHECK)
    a, pins = run.verify(h["plan"], h["base"])
    if h["pins"] != pins or {s: sha(z) for s, z in run.FILES.items()} != h["files"]:
        raise ValueError("Changed implementation or predictions")
    record = read(run.SCORED)
    if sha(old.previous.RESULT) != record["previous"] or sha(old.PUBLIC) != h["base"]:
        raise ValueError("primary score drift")
    return h, a, record


def compare(r, arm):
    return dict(
        before=sum(z[arm] for z in r),
        after=sum(z["now"] for z in r),
        **old.previous.contrast([z["cluster"] for z in r], [int(z["now"]) - int(z[arm]) for z in r]),
    )


def intervals(rows, practice):
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"]].append(r)

    def measure(g, k):
        if k == "held":
            return {
                a: dict(
                    before=sum(z[a] for z in g), after=sum(z["now"] for z in g), **old.pairs(g, "now", a)
                )
                for a in ("initial", "practice")
            }
        return {a: compare(g, a) for a in ("initial", "practice")}

    out = {k: measure(g, k) for k, g in groups.items()}
    for k, z in out.items():
        if k == "held":
            a = practice["new"]["scores"]
            prior, after = a["old"], a["free"]
        else:
            a = practice["regression"]["panels"][k]
            prior, after = a["before"], a["after"]
        if prior != z["initial"]["before"] or after != z["practice"]["before"]:
            raise ValueError("incorrect primary total")
    if set(groups) != {"held", *practice["regression"]["panels"]}:
        raise ValueError("missing group")
    return out


def main(pin):
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    t = time.perf_counter()
    h, a, scores = close(pin)
    _, n, _, panels = run.cohorts(a)
    _, joint = old.language()
    fixture = read(old.previous.RESULT)
    raw = load_rows(old.previous.ROWS, fixture["rows"])
    held = load_rows(old.KEY, n["key"])
    rows = []
    lone = 0
    maxerr = 0
    for name, (images, requests) in panels.items():
        familiar = name == "regression"
        controls = (
            load_rows(old.OLD, scores["reused"]) if familiar else load_rows(old.NEW, scores["held"])
        )
        latest = load_rows(run.FILES[name], h["files"][name])
        for i, (reply, r, prior, ref) in enumerate(
            zip(latest, requests, controls, raw if familiar else held, strict=True)
        ):
            if any(x["id"] != i for x in (reply, r, prior, ref)):
                raise ValueError("changed addresses")
            bank = Folio(tuple(images[k] for k in r["objects"]))
            got = old.previous.recover(joint, bank, r, reply, "visual")
            if got["basis"]["mode_changes"]:
                raise ValueError("Glyph mode mismatch")
            maxerr = max(maxerr, got["basis"]["slot_error"])
            if familiar:
                gold = ref["target"]
                g = prior["condition"]
                first = ref["scores"]["visual"]
                after = prior["new"]
                cluster = ref["cluster"]
                if r["objects"] != ref["objects"] or cluster != prior["cluster"]:
                    raise ValueError("different prompt")
            else:
                gold = ref["expected"]
                g = "held"
                first, after = prior["before"], prior["after"]
                cluster = ref["cluster"]
                if cluster != prior["cluster"] or ref["answer"] != r["objects"][2 * ref["key"] + 1]:
                    raise ValueError("misaddressed query")
            single = sum(v >= run.model.V for v in r["visual"]) == 1
            same = first["ids"] == got["ids"]
            if single:
                lone += 1
                if not same:
                    raise ArithmeticError("Changed a lone picture")
            rows.append(
                dict(
                    id=i,
                    cluster=cluster,
                    panel=g,
                    initial=old.hit(first, gold),
                    practice=old.hit(after, gold),
                    now=old.hit(got, gold),
                    lone=single,
                    unchanged=same,
                    response=got,
                )
            )
    if len(rows) != 9070:
        raise ValueError("incomplete answers")
    results = intervals(rows, scores)
    gate = (
        results["held"]["initial"]["interval"][0] > 0
        and all(
            results[k]["initial"]["interval"][0] > -0.02
            for k in ("hand.different", "reading.part", "reading.whole")
        )
        and results["history.ordered"]["initial"]["losses"] == 0
    )
    out = dict(
        panels=results,
        n=len(rows),
        unchanged=sum(z["unchanged"] for z in rows),
        lone=lone,
        unchanged_lone=sum(z["unchanged"] and z["lone"] for z in rows),
        max_slot_error=maxerr,
        stopped=sum(z["response"]["stop"] == "eos" for z in rows),
        freeze=pin,
        script=sha(__file__),
        scores=sha(old.__file__),
        ledger=save_rows(LEDGER, rows),
        seconds=time.perf_counter() - t,
        peak_kib=resource.getrusage(0).ru_maxrss,
        eligible=gate,
    )
    write(RESULT, out)
    print("verified", sha(RESULT), lone, gate, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
