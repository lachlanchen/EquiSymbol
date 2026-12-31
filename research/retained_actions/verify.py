"""Independently read the physical glyph packets. Count decisions at the output."""

from collections import Counter
from zipfile import ZipFile
import sys
import re
import numpy as np
from research.answer_bridge import check as original
from research.bilingual_desk import grade as bilingual
from research.return_value import study as old
from equisymbol.number_places import SCALE
from . import study as s, grade
from .emit import link
from .study import first


def check_packets(z, d, items, labels, retention):
    unpack = original.read(z)
    hits = Counter()
    for j, (r, log) in enumerate(zip(items, s.rows(d, link.LOG), strict=True)):
        i = j % len(labels)
        ref = labels[i]
        assert r["id"] == ref["id"] == log["id"] and i == log["i"] == r["i"]
        assert r["view"] == log["view"] == ("pictured" if j < len(labels) else "typed")
        expected = {original.normalize(x) for x in [ref["final"], *ref["aliases"]]} - {
            ""
        }
        for k in s.ARMS:
            keys = {}
            score = {}
            actions = {}
            for field, t in log["rows"].items():
                row = t[k]
                packet, value = unpack(row.get("event"))
                keys[field] = packet
                actions[field] = row.get("error") or (
                    row["event"]["response"]["operation"] if packet else "decline"
                )
                parsed = original.normalize(value or "")
                score[field] = int(
                    parsed == original.normalize(ref["entity"])
                    if field == "first"
                    else parsed in expected
                )
                hits["requests"] += 1
                hits["connected"] += int(bool(packet))
            score.update(
                both=score["first"] & score["via"],
                bypassed=max(0, score["via"] - score["first"]),
                changed=int(keys["via"] != keys["exchanged"]),
                first_accept=int(bool(keys["first"])),
                second_accept=int(bool(keys["via"])),
            )
            assert r["fields"][k] == dict(score=score, actions=actions, packets=keys)
    control = old.read("result", old.read("check", first.CONTROL)["result"])
    numeric = list(
        old.rows(
            old.read("course", old.read("freeze", control["freeze"])["course"]),
            "labels.gz",
        )
    )
    gold = bilingual.keys()
    table = {
        x: dict(n=0, **{k: dict(hit=0, quote=0, refusal=0) for k in s.ARMS})
        for x in ("switch", "en", "zh")
    }
    for event, trial in zip(s.rows(d, link.OLD), retention, strict=True):
        k, i = event["corpus"], event["i"]
        assert (i, k, event["id"]) == (trial["i"], trial["corpus"], trial["id"])
        table[k]["n"] += 1
        for arm in s.ARMS:
            item = event.get("parts", {}).get(arm)
            packet, value = unpack(item)
            hits["prior"] += 1
            if k == "switch":
                integer = numeric[i]["label"][-1]
                a, b = divmod(abs(integer), SCALE)
                want = ("-" if integer < 0 else "") + str(a)
                if b:
                    want += "." + str(b).zfill(6).rstrip("0")
                got = dict(hit=int(value == want), refusal=0, quote=0)
            else:
                accepted = gold[i][0]
                decline = int(item is not None and packet is None and not accepted)
                match = int(
                    packet is not None and re.sub(r"\s+", "", value or "") in accepted
                )
                quote = int(match and item["response"]["operation"] == "quote")
                got = dict(hit=decline + match, quote=quote, refusal=decline)
            assert got == trial["fields"][arm]
            for key, v in got.items():
                table[k][arm][key] += v
    assert hits["prior"] == 1656 * 5 and hits["requests"] == len(labels) * 2 * 5 * 4
    return dict(hits), table


def checked(result, ledger):
    count = 0
    for mode in link.VIEWS:
        cases = [x for x in ledger if x["view"] == mode]
        n = len(cases) // 2
        sampled = np.random.Generator(np.random.PCG64(30270422)).integers(
            n, size=(10000, n)
        )
        mult = np.stack([np.bincount(v, minlength=n) for v in sampled])
        for kind, by_arm in result[mode]["table"].items():
            for arm, row in by_arm.items():
                sub = [
                    r["fields"][arm]
                    for r in cases
                    if kind == "all" or r["structured"] == (kind == "relation")
                ]
                assert len(sub) == row["n"]
                for k, v in row.items():
                    if k in ("n", "actions"):
                        continue
                    assert sum(x["score"][k] for x in sub) == v
                for k, a in row["actions"].items():
                    assert Counter(x["actions"][k] for x in sub) == a
        for key, summary in result[mode]["contrasts"].items():
            if key.endswith("_both"):
                x, y = next(
                    (x, y) for x in s.ARMS for y in s.ARMS if f"{x}_{y}_both" == key
                )
                a = b = "both"
            else:
                x, b = key.split("_via_")
                y = x
                a = "via"
            dif = np.array(
                [c["fields"][x]["score"][a] - c["fields"][y]["score"][b] for c in cases]
            )
            values = (mult @ (dif[::2] + dif[1::2])) / (2 * n)
            assert (
                summary["wins"] == (dif > 0).sum()
                and summary["losses"] == (dif < 0).sum()
            )
            assert dif.mean() == summary["delta"]
            for name, p in (("ci", 2.5), ("adjusted", 2.5 / 3)):
                assert np.allclose(
                    np.percentile(values, [p, 100 - p]),
                    summary[name],
                    rtol=0,
                    atol=1e-13,
                )
                count += 1
    assert count == 64
    return count


def choose(grades, previous):
    for name in ["preserve", "third_preserve", "third_separate"]:
        if previous["en"][name]["quote"] < 37 or previous["zh"][name]["quote"] < 77:
            continue
        if any(
            (v["incoming"]["hit"] - v[name]["hit"]) * 100 > 3 * v["n"]
            for v in previous.values()
        ):
            continue
        if (
            min(
                grades[name + z]["adjusted"][0]
                for z in ("_incoming_both", "_via_exchanged")
            )
            > 0
        ):
            return name
    return "incoming"


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        s.R / "grade.py",
        s.R / "verify.py",
        first.R / "check.py",
    )
    out = s.read("result", pin)
    read, _, labels = grade.sealed(out["freeze"])
    ledger = list(s.rows(out, grade.ITEMS))
    previous = list(s.rows(out, grade.REPEAT))
    with ZipFile(s.file(read, link.INK)) as z:
        counts, retained = check_packets(z, read, ledger, labels, previous)
    assert retained == out["retention"]
    n = checked(out["scores"], ledger)
    approved = choose(out["scores"]["pictured"]["contrasts"], retained)
    assert approved == out["decision"]["choice"]
    s.finish(
        "check",
        t,
        b,
        result=pin,
        counts=counts,
        choice=approved,
        intervals=n,
        pairs=len(labels) // 2,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
