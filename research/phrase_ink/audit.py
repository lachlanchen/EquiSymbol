"""Recount the bilingual test from glyph pixels, source ledgers and blinded votes.

This pass never imports the score producer. It uses corpus order and hashes,
the opening of each printed strip and an independent character counter.
"""

from collections import Counter, defaultdict
from math import fsum
import sys
from zipfile import ZipFile
from hashlib import sha256
import hmac


import numpy as np
import orjson

from equisymbol.ink_translation.addresses import Surface
from research.following_ink import audit as old
from equisymbol.paired_stream import PairedStrip
from . import study as s
from .study import c

NEW = ("frozen_run", "frozen_mark", "adapted_run", "adapted_mark")
SYSTEMS = (*NEW, "full", "write")
VIEWS = ("picture", "typed")
PANELS = ("typeset", "screen", "document")
SEED = 30270306


numeric, clean, overlap, sources = old.numeric, old.clean, old.overlap, old.sources


def bootstrap(values, groups):
    # Count copies of each original document, distinct from a lookup of
    # cluster totals in the order sampled.
    grouped = sorted(set(groups))
    z = np.array([grouped.index(k) for k in groups])
    size = len(grouped)
    a = np.array(values, dtype=float)
    rng = np.random.Generator(np.random.PCG64(SEED))
    counts = np.asarray(
        [np.bincount(i, minlength=size) for i in rng.integers(size, size=(10000, size))]
    )
    x = counts[:, z]
    samples = (x @ a) / x.sum(1)
    return [float(fsum(a) / a.size), *np.percentile(samples, [2.5, 97.5]).tolist()]


def readings(proposals):
    bank = Surface(s.old.inventory()["grid"])

    # Both sides of each glyph packet must spell the answer using only its pixels.
    # Address checks do not use packet reading labels.
    def cell(v):
        return v.width, v.height, v.rgba

    palette = {cell(bank.picture[j]): j for j in range(2, len(bank.picture))}
    assert len(palette) == len(bank.picture) - 2
    observed = set()
    decoded = []
    totals = Counter()
    with ZipFile(s.file(proposals, "replies.zip")) as z:
        for i, p in enumerate(s.rows(proposals, "replies.jsonl.gz")):
            assert p["index"] == i and set(p["answers"]) == set(NEW)
            for arm in NEW:
                v = p["answers"][arm]
                if v["packet"]:
                    key = v["packet"]
                    raw = z.read(key + ".eqr")
                    assert sha256(raw).hexdigest() == key
                    a = PairedStrip.loads(raw)
                    observed.add(key + ".eqr")
                    for side in (a.original, a.reading):
                        body = [palette[cell(m)] for m in side.cells]
                        assert (
                            body == v["actions"]
                            and "".join(bank.names[k] for k in body) == v["text"]
                        )
                        totals["cells_both_streams"] += len(body)
                else:
                    assert v["actions"] == [] and not v["text"]
                assert 0 <= len(v["actions"]) <= 128 and v["stop"] == (
                    "limit" if len(v["actions"]) == 128 else "eos"
                )
                totals["replies"] += 1
            decoded.append(p)
        assert observed == set(z.namelist()) and len(observed) == proposals["packets"]
    assert len(decoded) == proposals["issued"]
    return decoded, dict(totals, unique=len(observed))


def votes(verified, evaluation, selection, access, decoded, pick):
    value = {r["id"]: r["grade"] for r in s.rows(evaluation, "assessment.jsonl.gz")}
    first = [v for v in s.old.rows(selection, "windows.jsonl.gz") if v["section"] == 0]
    rank = ("speech", "social", "news", "literary")
    groups = defaultdict(list)
    for v in first:
        groups[v["domain"]].append(v)
    chosen = sorted(
        (i, rank.index(k), row["id"], row["prompt"])
        for k, part in groups.items()
        for i, row in enumerate(sorted(part, key=lambda x: x["order"]))
    )[:32]
    salt = s.file(verified, "review-key.bin").read_bytes()
    cards = {
        r["id"]: (r["source"], r["reply"])
        for r in s.rows(verified, "anonymous.jsonl.gz")
    }
    assert len(chosen) == 32 and cards.keys() == value.keys()
    bound = {}
    for _, _, key, prompt in chosen:
        i = access["document", key, "picture"]
        for mode in (pick, "full"):
            x = decoded[i]["answers"][mode]["text"].strip() if i is not None else ""
            card = hmac.new(salt, orjson.dumps([key, x]), "sha256").hexdigest()[:20]
            assert cards[card] == (prompt, x) and (x or value[card] == "miss")
            bound[key, mode] = value[card]
    assert len(bound) == 64
    return bound


def recount(items, reservation, decoded, access, marks):
    extra = defaultdict(dict)
    records = list(sources(reservation))
    assert len(items) == len(records) == 459
    state = Counter()
    error = 0.0
    for (panel, group, ids, prompt, reference, fresh), entry in zip(
        records, items, strict=True
    ):
        assert (
            panel == entry["panel"]
            and entry["group"] == group
            and fresh == entry["fresh"]
        )
        assert entry["windows"] == [[panel, j] for j in ids]
        assert entry["eligible"] == (
            len(numeric(prompt)) > 0 and numeric(prompt) == numeric(reference)
        )
        gt = Counter(numeric(reference))
        shared = gt & Counter(numeric(prompt))
        for view in VIEWS:
            selected = [access[panel, key, view] for key in ids]
            for arm in SYSTEMS:
                table = entry["methods"][arm][view]
                records_ = [
                    decoded[i]["answers"][arm]
                    if i is not None
                    else {"text": "", "stop": "unavailable", "actions": []}
                    for i in selected
                ]
                prediction = "".join(z["text"] for z in records_)
                assert table["spelling"] == c.digest(prediction)
                score, alt = overlap(prediction, reference)
                error = max(
                    error, abs(score - table["order"]), abs(alt - table["pooled"])
                )
                assert Counter(t["stop"] for t in records_) == table["stops"]
                assert sum(len(t["actions"]) for t in records_) == table["emitted"]
                assert len(records_) == table["parts"]
                assert table["complete"] == sum(
                    t["stop"] == "eos" and bool(clean(t["text"])) for t in records_
                )
                assert table["empty"] == sum(not clean(t["text"]) for t in records_)
                assert table["exact"] == (clean(prediction) == clean(reference))
                nums = numeric(prediction)
                assert (nums == numeric(reference)) == table["sequence"]
                assert (
                    len(nums),
                    gt.total(),
                    shared.total(),
                    (Counter(nums) & gt).total(),
                    (Counter(nums) & shared).total(),
                ) == tuple(
                    table[t] for t in ("shown", "supplied", "common", "hit", "found")
                )
                if view == "picture" and (ids[0], arm) in marks:
                    assert entry["masked"][arm] == {
                        "grade": marks[ids[0], arm],
                        "stopped": bool(clean(records_[0]["text"]))
                        and records_[0]["stop"] == "eos",
                    }
                    state["graded"] += 1
                state["impressions"] += len(records_)
                state["measures"] += 1
                extra[arm, view][panel, ids[0]] = prediction
    for index, (panel, group, ids, prompt, reference, fresh) in enumerate(records):
        donor = None
        for delta in range(1, len(records)):
            alt = records[(index + delta) % len(records)]
            if alt[0] == panel and alt[1] != group:
                donor = alt
                break
        assert donor and donor[1] == items[index]["donor"]
        for arm in SYSTEMS:
            for view in VIEWS:
                score, _ = overlap(extra[arm, view][panel, donor[2][0]], reference)
                error = max(
                    error, abs(items[index]["methods"][arm][view]["exchanged"] - score)
                )
                state["swaps"] += 1
    assert error < 1e-12 and state["graded"] == 64
    return dict(state, max_abs=error)


def totals(rows, meta, pick):
    assert (
        len(rows) == meta["units"]
        and len(set(r["group"] for r in rows)) == meta["documents"]
    )
    errors = []
    for arm in SYSTEMS:
        for view in VIEWS:
            t = meta["score"][view][arm]
            vs = [v["methods"][arm][view] for v in rows]
            for name in (
                "complete",
                "empty",
                "parts",
                "emitted",
                "found",
                "common",
                "supplied",
                "hit",
                "shown",
                "exact",
            ):
                assert t[name] == sum(v[name] for v in vs)
            for name in ("order", "pooled", "exchanged"):
                errors.append(abs(t[name] - fsum(v[name] for v in vs) / len(vs)))
            assert t["digits"] == sum(v["eligible"] for v in rows)
            assert t["sequences"] == sum(
                x["sequence"] for v, x in zip(rows, vs) if v["eligible"]
            )
            if view == "picture":
                m = [x["masked"][arm] for x in rows if arm in x["masked"]]
                assert (
                    Counter(g["grade"] for g in m) == t["grades"]
                    and len(m) == t["readings"]
                )
                assert t["whole"] == sum(
                    g["grade"] == "whole" and g["stopped"] for g in m
                )

    checks = {}
    actual = meta["contrasts"]
    for key in (x for x in SYSTEMS if x != pick):
        checks[key] = (pick, key, "order", actual[key])
    checks["switch"] = (pick, pick, "exchanged", actual["switch"])
    for k in ("run", "mark"):
        key = "training_" + k
        checks[key] = ("adapted_" + k, "frozen_" + k, "order", meta["matched"][key])
    for k in ("adapted", "frozen"):
        key = "grouping_" + k
        checks[key] = (k + "_mark", k + "_run", "order", meta["matched"][key])
    for k, (left, right, measure, raw) in checks.items():
        values = [
            r["methods"][left]["picture"]["order"]
            - r["methods"][right]["picture"][measure]
            for r in rows
        ]
        stat = bootstrap(values, [r["group"] for r in rows])
        errors.extend(
            abs(a - b) for a, b in zip(stat, [raw["mean"], *raw["ci"]], strict=True)
        )
    assert max(errors) < 1.0e-12
    return dict(comparisons=len(checks), error=max(errors))


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "audit.py",
        s.old.R / "audit.py",
        s.old.path("outputs"),
        s.old.path("reservation"),
        c.check(s.path("score"), pin),
    )
    score = s.read("score", pin)
    assert score["seed"] == SEED and score["draws"] == 10000
    records = list(s.rows(score, "scores.jsonl.gz"))
    verified = s.read("verification", score["verification"])
    ballot = s.read("ballot", score["ballot"])
    assert ballot["verification"] == score["verification"]
    doc = s.read("outputs", verified["outputs"])
    assert ballot["outputs"] == score["outputs"] == verified["outputs"]
    family = s.prior("reservation")
    assert verified["reservation"] == s.ARCHIVES["reservation"]
    decoded, test = readings(doc)
    prior, _ = old.readings(s.prior("outputs"))
    for a, before in zip(decoded, prior, strict=True):
        assert a["runs"] == before["runs"]
        a["answers"].update({k: before["answers"][k] for k in ("full", "write")})
    lookup = {
        (r["panel"], r["id"], r["view"]): r["location"]
        for r in s.rows(doc, "index.jsonl.gz")
    }
    assert len(lookup) == doc["calls"]
    pick = score["method"]
    assert s.read("choice", score["choice"])["method"] == pick
    grades = votes(verified, ballot, family, lookup, decoded, pick)
    check = recount(records, family, decoded, lookup, grades)
    panels = {
        p: totals([r for r in records if r["panel"] == p], score["panels"][p], pick)
        for p in PANELS
    }
    data = score["panels"]
    accept = True
    for label in ("typeset", "document"):
        q = data[label]["score"]["picture"][pick]
        bars = data[label]["contrasts"]
        accept = accept and q["order"] >= 0.25 and q["complete"] * 20 >= q["parts"] * 19
        accept = (
            accept
            and min(bars[x]["ci"][0] for x in ("full", "write")) > 0
            and bars["switch"]["ci"][0] > 0.12
        )
    accept = (
        accept
        and data["typeset"]["score"]["picture"][pick]["sequences"] >= 36
        and data["screen"]["contrasts"]["write"]["ci"][0] > -0.025
    )
    assert accept == score["decision"]["numerical"]
    print(test, panels, check, accept, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        outputs=score["outputs"],
        method=pick,
        choice=score["choice"],
        tests=test,
        verification=check,
        panels=panels,
        numerical=accept,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
