"""Recount from the returned EQG, including every missing event and whole-pair interval."""

from collections import Counter
from functools import lru_cache
import re
import sys
import unicodedata
from zipfile import ZipFile
import numpy as np
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from research.return_value import study as old
from research.bilingual_desk import grade as bilingual
from . import study as s, emit, grade, oracle
from .study import c


def normalize(text):
    return "".join(
        x for x in unicodedata.normalize("NFKC", text).casefold() if x.isalnum()
    )


def read(bank):
    @lru_cache(4096)
    def view(packet, png):
        raw = bank.read(packet)
        photo = bank.read(png)
        assert c.digest(raw) == packet and c.digest(photo) == png
        strip = Carrier.receive(lexicon(), raw)
        assert strip.ink == Folio.read(photo).strip_labels()
        return None if strip.unidentified else "".join(strip.characters)

    def extract(event):
        if event is None or event["response"] is None:
            return None, None
        meta = event["response"]["output"]
        k = meta["packet"]
        value = view(k, meta["png"])
        assert value == meta["text"] and event["response"]["stop"] == "complete"
        return k, value

    return extract


def recount(items, base, assisted, labels, bank, additional):
    seen = Counter()
    for j, (row, r, o) in enumerate(zip(items, base, assisted, strict=True)):
        i = j % len(labels)
        expected = labels[i]
        assert row["i"] == r["i"] == o["i"] == i and row["id"] == expected["id"]
        assert row["pair"] == i // 2 and row["view"] == (
            "pictured" if j < len(labels) else "typed"
        )
        second = {normalize(q) for q in [expected["final"], *expected["aliases"]]} - {
            ""
        }
        for arm in s.ARMS:
            ref = row["fields"][arm]
            trials = {}
            output = {}
            actions = {}
            for name, arms in {**r["rows"], **o["rows"]}.items():
                item = arms[arm]
                event = item.get("event")
                k, v = (additional if name == "oracle" else bank)(event)
                y = {normalize(expected["entity"])} if name == "first" else second
                trials[name] = int(normalize(v or "") in y)
                actions[name] = item.get("error") or (
                    event["response"]["operation"] if k else "decline"
                )
                output[name] = k
                seen["requests"] += 1
                seen["returned"] += int(k is not None)
            assert output == ref["packets"] and actions == ref["actions"]
            trials.update(
                both=trials["via"] & trials["first"],
                changed=int(output["via"] != output["exchanged"]),
                rescued=max(0, trials["oracle"] - trials["via"]),
                lost=max(0, trials["via"] - trials["oracle"]),
                bypassed=max(0, trials["via"] - trials["first"]),
                no_first=int("error" in r["rows"]["first"][arm]),
                no_second=int("error" in r["rows"]["via"][arm]),
                first_accept=int(bool(output["first"])),
                second_accept=int(bool(output["via"])),
            )
            assert trials == ref["score"]
    assert seen["requests"] == len(labels) * 2 * 5 * 3
    return seen


def retention(d, previous, bank):
    result = old.read("result", old.read("check", s.CONTROL)["result"])
    controls = old.read("freeze", result["freeze"])
    answers = list(old.rows(old.read("course", controls["course"]), "labels.gz"))
    gold = bilingual.keys()
    records = {}
    for r in old.rows(controls, emit.controls.LOG):
        if r["corpus"] in ("switch", "en", "zh") and r["view"] == "pictured":
            records[r["corpus"], r["i"]] = r
    assert len(records) == len(previous) == 1656
    levels = {k: Counter({m: 0 for m in s.ARMS}) for k in ("en", "zh", "switch")}
    for event, trial in zip(s.rows(d, emit.OLD), previous, strict=True):
        k, n = event["corpus"], event["i"]
        older = records.pop((k, n))
        assert (
            event["id"] == trial["id"] == older["id"]
            and event["group"] == older["group"]
        )
        assert event.get("error") == older.get("error")
        if "error" not in event:
            assert event["parts"]["incoming"] == older["parts"]["cloze"]
        levels[k]["n"] += 1
        for arm in s.ARMS:
            e = event.get("parts", {}).get(arm)
            p, t = bank(e)
            if k == "switch":
                wanted = answers[n]["label"][-1]
                # The stored quantity is an exact signed integer in fixed-point units.
                from equisymbol.number_places import SCALE

                whole, rest = divmod(abs(wanted), SCALE)
                target = ("-" if wanted < 0 else "") + str(whole)
                if rest:
                    target += ("." + str(rest).zfill(len(str(SCALE)) - 1)).rstrip("0")
                hit = t == target
            else:
                acceptable = gold[n][0]
                hit = (
                    (e is not None and not acceptable)
                    if p is None
                    else re.sub(r"\s+", "", t or "") in acceptable
                )
            assert int(hit) == trial["hits"][arm]
            levels[k][arm] += int(hit)
    assert not records
    return {k: dict(v) for k, v in levels.items()}


def check(rows, report):
    count = 0
    for v in emit.VIEWS:
        items = [x for x in rows if x["view"] == v]
        n = len(items) // 2
        draws = np.random.Generator(np.random.PCG64(30270420)).integers(
            n, size=(10000, n)
        )
        frequencies = np.stack([np.bincount(x, minlength=n) for x in draws])
        for name, sub in report[v]["table"].items():
            keep = [
                x
                for x in items
                if name == "all" or x["structured"] == (name == "relation")
            ]
            for k, a in sub.items():
                assert len(keep) == a["n"]
                for key in grade.FIELDS:
                    assert sum(z["fields"][k]["score"][key] for z in keep) == a[key]
                for p, counts in a["actions"].items():
                    assert Counter(z["fields"][k]["actions"][p] for z in keep) == counts
        for key, actual in report[v]["contrasts"].items():
            k, b, z = key.split("_")
            if b in s.ARMS:
                other = b
                field = z
            else:
                other = k
                field = b
            diff = np.asarray(
                [
                    r["fields"][k]["score"][field] - r["fields"][other]["score"][z]
                    for r in items
                ]
            )
            values = (frequencies @ (diff[::2] + diff[1::2])) / (2 * n)
            assert np.allclose(
                np.percentile(values, [2.5, 97.5]), actual["ci"], atol=1e-13, rtol=0
            )
            assert diff.mean() == actual["delta"]
            assert (diff == 1).sum() == actual["wins"] and (diff == -1).sum() == actual[
                "losses"
            ]
            count += 1
    assert count == 48
    return count


def winner(old, report):
    q = report["pictured"]["contrasts"]
    valid = []
    for arm in ("separate", "paired"):
        if (
            min(q[arm + "_incoming_both"]["ci"][0], q[arm + "_via_exchanged"]["ci"][0])
            <= 0
        ):
            continue
        if any(100 * (x["incoming"] - x[arm]) > 3 * x["n"] for x in old.values()):
            continue
        valid.append(arm)
    if not valid:
        return "incoming"
    if len(valid) == 2 and q["paired_separate_both"]["ci"][0] > 0:
        return "paired"
    return valid[0]


def main(pin):
    tick, b = s.begin("check", s.path("result"), s.R / "check.py", s.R / "grade.py")
    report = s.read("result", pin)
    d, _, labels, _, ex = grade.load(report["oracle"])
    rows = list(s.rows(report, grade.GRADES))
    prev = list(s.rows(report, grade.PRIOR))
    assert len(rows) == 2 * len(labels) and report["verified"]
    with ZipFile(s.file(d, emit.INK)) as z, ZipFile(s.file(ex, oracle.INK)) as z2:
        ink = read(z)
        scores = recount(
            rows, s.rows(d, emit.LOG), s.rows(ex, oracle.LOG), labels, ink, read(z2)
        )
        previous = retention(d, prev, ink)
        assert previous == report["retention"]
    intervals = check(rows, report["scores"])
    pick = winner(previous, report["scores"])
    assert pick == report["decision"]["choice"]
    s.finish(
        "check",
        tick,
        b,
        result=pin,
        counts=dict(scores),
        pairs=len(labels) // 2,
        retention=len(prev) * 3,
        earlier_equal=len(prev),
        intervals=intervals,
        choice=pick,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
