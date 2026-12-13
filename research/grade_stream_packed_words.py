"""Reconstitute the two private picture panels and recount exact ordered outputs."""

from __future__ import annotations
from collections import defaultdict
import statistics
import sys
import time

from radial.stream_folio import Folio
from research import emit_stream_packed_words as exp
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import write, read, sha

RESULT = exp.PUBLIC / "result.json"
LEDGER = exp.LOCAL / "scored.jsonl.gz"
panel = exp.panel
old = panel.old


def validate(pin):
    if not __debug__ or sha(exp.FREEZE) != pin:
        raise ValueError("Missing joint seal")
    doc = read(exp.FREEZE)
    inp, lock = exp.check(doc["plan"])
    if (
        doc["pins"] != lock
        or doc["resources"]["swap_bytes"]
        or doc["resources"]["seconds"] >= 10800
        or sha(exp.TRIAL) != doc["probe"]
        or sha(exp.REPEAT) != doc["repeats"]
        or any(sha(f) != doc["files"][k] for k, f in exp.FILES.items())
    ):
        raise ValueError("Changed answers or inputs")
    return doc, inp


def group(rows, name):
    contrast = (
        old.pairs(rows, "packed", "prior")
        if name == "held"
        else old.previous.contrast(
            [r["cluster"] for r in rows], [int(r["packed"]) - int(r["prior"]) for r in rows]
        )
    )
    return dict(
        **contrast,
        reference=sum(r["prior"] for r in rows),
        compact=sum(r["packed"] for r in rows),
        surfaces=sum(r["same"] for r in rows),
        actions=sum(r["ids"] for r in rows),
        terminations=sum(r["response"]["stop"] == "eos" for r in rows),
        ended_before=sum(r["stop"] for r in rows),
    )


def grade(pin):
    if LEDGER.exists() or RESULT.exists():
        raise FileExistsError(RESULT)
    cg = cpu()
    t = time.perf_counter()
    doc, selection = validate(pin)
    _, m, _, panels = exp.run.cohorts(selection)
    _, joint = old.language()
    h = read(old.previous.RESULT)
    ref = load_rows(old.previous.ROWS, h["rows"])
    held = load_rows(old.KEY, m["key"])
    previous = iter(load_rows(panel.LEDGER, read(panel.RESULT)["ledger"]))
    replicates = iter(load_rows(exp.REPEAT, doc["repeats"]))
    ledger = []
    times = defaultdict(list)
    groups = defaultdict(list)
    for branch, (images, requests) in panels.items():
        fresh = load_rows(exp.FILES[branch], doc["files"][branch])
        new = branch == "practice"
        for i, (source, answer, reference) in enumerate(
            zip(requests, fresh, held if new else ref, strict=True)
        ):
            q = next(previous)
            if (
                not all(r["id"] == i for r in [source, answer, q, reference])
                or q["cluster"] != reference["cluster"]
            ):
                raise ValueError("Witness ordering")
            bank = Folio(tuple(images[j] for j in source["objects"]))
            item = old.previous.recover(joint, bank, source, answer, "visual")
            single = None
            if i < 32:
                saved = next(replicates)
                if (saved["id"], saved["part"]) != (i, branch):
                    raise ValueError("Incorrect singleton")
                check = old.previous.recover(joint, bank, source, saved, "visual")
                single = all(check[a] == item[a] for a in ("surface", "ids", "stop"))
                times[branch].append(saved["seconds"])
            if new:
                assert reference["answer"] == source["objects"][2 * reference["key"] + 1]
                assert reference["expected"] == Folio((images[reference["answer"]],)).fingerprint
                target = reference["expected"]
                assert q["panel"] == "held"
            else:
                assert source["objects"] == reference["objects"] and q["panel"] != "held"
                target = reference["target"]
            r = q["response"]
            assert old.hit(r, target) == q["now"]
            row = dict(
                branch=branch,
                id=i,
                panel=q["panel"],
                cluster=q["cluster"],
                prior=q["now"],
                packed=old.hit(item, target),
                same=r["surface"] == item["surface"],
                ids=r["ids"] == item["ids"],
                stop=r["stop"] == "eos",
                repeat=single,
                response=item,
            )
            groups[q["panel"]].append(row)
            ledger.append(row)
    assert next(previous, None) is None and next(replicates, None) is None and len(ledger) == 9070
    totals = {k: group(g, k) for k, g in groups.items()}
    indicators = ("held", "hand.different", "reading.whole", "reading.part", "history.ordered")
    same = sum(r["repeat"] is True for r in ledger)
    extra = sum(int(r["stop"]) - int(r["response"]["stop"] == "eos") for r in ledger)
    basis = sum(r["response"]["basis"]["mode_changes"] for r in ledger)
    outcome = all(totals[k]["interval"][0] > -0.02 for k in indicators) and extra * 100 <= len(ledger)
    assert validate(pin)[0] == doc
    write(
        RESULT,
        dict(
            freeze=pin,
            n=len(ledger),
            panels=totals,
            eligible=outcome,
            agreement=sum(r["same"] for r in ledger),
            identical_actions=sum(r["ids"] for r in ledger),
            paired_same=same,
            paired_total=sum(len(k) for k in times.values()),
            seconds={k: statistics.median(s) for k, s in times.items()},
            extra_unended=extra,
            mode_changes=basis,
            max_field_difference=max(r["response"]["basis"]["slot_error"] for r in ledger),
            rows=save_rows(LEDGER, ledger),
            cost=receipt(cg, t),
        ),
    )
    print("assessed", sha(RESULT), outcome, same, extra, basis)


if __name__ == "__main__":
    grade(sys.argv[1])
