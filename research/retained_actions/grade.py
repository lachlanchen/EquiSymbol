"""Neither read nor recompute a reference until all five readers have finished."""

import sys
from collections import Counter
import numpy as np
from research.answer_bridge import grade as prev
from . import freeze, study as s
from .emit import link, pop, requests
from .study import c, first

ITEMS = "hits.gz"
REPEAT = "retained.gz"
SCORES = (*link.PROBES, "both", "changed", "bypassed", "first_accept", "second_accept")
ADJUSTED = 0.025 / len(s.FITS)


def sealed(pin):
    release = s.read("freeze", pin)
    read, panel = freeze.open_prints(release["read"])
    assert release["verified"] and all(
        read[k] == release[k] for k in ("files", "weights", "panel")
    )
    inputs = requests(panel)
    labels = list(s.rows(panel, pop.PRIVATE))
    for r, t in zip(inputs, labels, strict=True):
        assert r["id"] == t["id"] == first.key("public", t["original"])
        assert t["entity"] in r["first"] and t["final"] in r["second"]
    return read, inputs, labels


def one(parts, arm, goal):
    packets = {}
    scores = {}
    actions = {}
    for key in link.PROBES:
        raw, text, mode = prev.value(parts[key][arm])
        packets[key] = raw
        actions[key] = mode
        scores[key] = int(
            text is not None and pop.norm(text) in goal[int(key != "first")]
        )
    scores.update(
        both=scores["first"] * scores["via"],
        changed=int(packets["via"] != packets["exchanged"]),
        bypassed=scores["via"] * (1 - scores["first"]),
        first_accept=int(bool(packets["first"])),
        second_accept=int(bool(packets["via"])),
    )
    return dict(packets=packets, actions=actions, score=scores)


def mark(read, inputs, labels):
    for j, out in enumerate(s.rows(read, link.LOG)):
        i = j % len(labels)
        target = labels[i]
        row = inputs[i]
        assert (
            out["i"] == i
            and out["id"] == row["id"]
            and out["view"] == link.VIEWS[j // len(labels)]
        )
        gold = [
            {pop.norm(target["entity"])},
            {pop.norm(v) for v in [target["final"], *target["aliases"]]} - {""},
        ]
        assert all(gold)
        parts = {k: one(out["rows"], k, gold) for k in s.ARMS}
        yield dict(
            i=i,
            id=row["id"],
            pair=i // 2,
            view=out["view"],
            fields=parts,
            structured=">>" in row["prompt"] or ">>" in row["prefix"] + row["suffix"],
        )


def totals(stream, arm):
    modes = {
        key: dict(Counter(x["fields"][arm]["actions"][key] for x in stream))
        for key in link.PROBES
    }
    return dict(
        n=len(stream),
        actions=modes,
        **{key: sum(x["fields"][arm]["score"][key] for x in stream) for key in SCORES},
    )


def compare(stream, draw):
    def values(arm, field):
        return np.asarray(
            [x["fields"][arm]["score"][field] for x in stream], dtype="i4"
        )

    def effect(x, y):
        v = prev.interval(x, y, draw)
        a = (x - y).reshape(-1, 2).mean(1)[draw].mean(1)
        v["adjusted"] = np.quantile(a, [ADJUSTED, 1 - ADJUSTED]).tolist()
        return v

    groups = dict(
        all=stream,
        relation=[x for x in stream if x["structured"]],
        natural=[x for x in stream if not x["structured"]],
    )
    e = {}
    for k in s.ARMS:
        for m in ["exchanged", "direct"]:
            e[f"{k}_via_{m}"] = effect(values(k, "via"), values(k, m))
        if k != "incoming":
            e[k + "_incoming_both"] = effect(
                values(k, "both"), values("incoming", "both")
            )
    for a, b in [("preserve", "separate"), ("third_preserve", "third_separate")]:
        e[f"{a}_{b}_both"] = effect(values(a, "both"), values(b, "both"))
    return dict(
        table={
            key: {k: totals(rows, k) for k in s.ARMS} for key, rows in groups.items()
        },
        contrasts=e,
    )


def repeated(read):
    past = prev.past
    doc = past.s.read("result", past.s.read("check", first.CONTROL)["result"])
    _, _, numbers = past.open_labels(doc["freeze"])
    printable = prev.sentences.paired.keys()
    for row in s.rows(read, link.OLD):
        m = row["corpus"]
        i = row["i"]
        fields = {}
        for arm in s.ARMS:
            if m == "switch":
                assert row["id"] == numbers[i]["id"]
                hit = int(
                    past.content(row, arm)[1]
                    == prev.numbers.decimal(numbers[i]["label"][-1])
                )
                fields[arm] = dict(hit=hit, quote=0, refusal=0)
            else:
                event = prev.sentences.outcome(row, arm, printable[i][0], None)
                hit = event["em"]
                fields[arm] = dict(
                    hit=hit,
                    quote=hit * int(event["status"] == "quote"),
                    refusal=hit * int(event["status"] == "decline"),
                )
        yield dict(i=i, id=row["id"], corpus=m, fields=fields)


def earlier_score(rows):
    out = {}
    for cap in ["en", "zh", "switch"]:
        a = [r for r in rows if r["corpus"] == cap]
        total = {
            k: {
                m: sum(x["fields"][k][m] for x in a)
                for m in ("hit", "quote", "refusal")
            }
            for k in s.ARMS
        }
        out[cap] = dict(n=len(a), **total)
    assert out["en"]["incoming"] == dict(hit=105, quote=40, refusal=65)
    assert out["en"]["separate"] == dict(hit=76, quote=31, refusal=45)
    assert out["zh"]["incoming"] == dict(hit=189, quote=80, refusal=109)
    return out


def decision(contrast, old):
    checks = {}
    for k in s.FITS:
        confirm = {
            metric: contrast[f"{k}_{key}"]["adjusted"][0] > 0
            for metric, key in [("joint", "incoming_both"), ("link", "via_exchanged")]
        }
        for m, x in old.items():
            confirm[m] = 100 * (x[k]["hit"] - x["incoming"]["hit"]) >= -3 * x["n"]
        for m, minimum in [("en", 37), ("zh", 77)]:
            confirm["quotes_" + m] = old[m][k]["quote"] >= minimum
        checks[k] = dict(qualifies=all(confirm.values()), requirements=confirm)
    choice = next((k for k in s.FITS if checks[k]["qualifies"]), "incoming")
    return dict(choice=choice, methods=checks)


def main(pin):
    t, b = s.begin(
        "result",
        s.path("freeze"),
        s.R / "grade.py",
        s.R / "emit.py",
        s.R / "freeze.py",
        first.R / "grade.py",
        "research/bilingual_desk/grade.py",
        "research/return_value/grade.py",
        "research/answer_address/grade.py",
    )
    d, inputs, labels = sealed(pin)
    items = list(mark(d, inputs, labels))
    past = list(repeated(d))
    assert len(items) == 2 * len(inputs) and len(past) == 1656
    n = len(inputs) // 2
    draws = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, (s.DRAWS, n))
    scores = {
        v: compare([x for x in items if x["view"] == v], draws) for v in link.VIEWS
    }
    old = earlier_score(past)
    result = decision(scores["pictured"]["contrasts"], old)
    print(old, result, flush=True)
    files = {ITEMS: c.rows(s.W / ITEMS, items), REPEAT: c.rows(s.W / REPEAT, past)}
    s.finish(
        "result",
        t,
        b,
        freeze=pin,
        scores=scores,
        retention=old,
        decision=result,
        pairs=n,
        files=files,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
