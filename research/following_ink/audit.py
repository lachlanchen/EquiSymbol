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
import unicodedata
import re

import numpy as np
import orjson

from equisymbol.ink_translation.addresses import Surface, printed
from equisymbol.paired_stream import PairedStrip
from . import study as s
from .study import c

SYSTEMS = ("full", "write", "generate")
VIEWS = ("picture", "typed")
PANELS = ("typeset", "screen", "document")
SEED = 30270228


def numeric(x):
    return re.findall("[0123456789]+", unicodedata.normalize("NFKC", x))


def clean(x):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", x))


def overlap(y, truth):
    left, right = clean(y), clean(truth)
    sums = []
    for n in range(1, 7):
        if n > min(len(left), len(right)):
            break

        def histogram(line):
            return Counter(zip(*(line[i:] for i in range(n))))

        a, b = histogram(left), histogram(right)
        tp = sum(min(n, b[k]) for k, n in a.items())
        m, ref = sum(a.values()), sum(b.values())
        sums.append((tp / m, tp / ref, 5 * tp / (4 * ref + m)))
    if not sums or not any(i[2] for i in sums):
        return 0.0, 0.0
    p, r, f = (fsum(i) / len(i) for i in zip(*sums))
    return f, 5 / (1 / p + 4 / r)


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
    bank = Surface(s.inventory()["grid"])

    # Both sides of each glyph packet must spell the answer using only its pixels.
    # Address checks do not use packet reading labels.
    def cell(v):
        return v.width, v.height, v.rgba

    palette = {cell(bank.picture[j]): j for j in range(2, len(bank.picture))}
    assert len(palette) == len(bank.picture) - 2
    observed = set()
    decoded = []
    totals = Counter()
    with ZipFile(s.file(proposals, "written.zip")) as z:
        for i, p in enumerate(s.rows(proposals, "decisions.jsonl.gz")):
            assert p["index"] == i and set(p["answers"]) == set(SYSTEMS)
            for arm in SYSTEMS:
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
        assert (
            observed == set(z.namelist())
            and len(observed) == proposals["unique_packets"]
        )
    assert len(decoded) == proposals["issued"]
    return decoded, dict(totals, unique=len(observed))


def crossings(proposals, decoded):
    totals = Counter()
    for item, trace in zip(decoded, s.rows(proposals, "routes.jsonl.gz"), strict=True):
        assert trace["index"] == item["index"]

        def actions(name):
            v = item["answers"][name]
            return v["actions"] + [1] * (v["stop"] == "eos")

        full = actions("full")
        gen = actions("generate")
        chain = trace["steps"]
        assert len(full) == len(chain)
        d = item["sensitivity"]
        diff = [i for i, a in enumerate(chain) if a[0] != a[8]]
        if not diff:
            assert full == gen and not d["changed"] and d["first_change"] is None
        else:
            j = diff[0]
            assert (
                full[:j] == gen[:j]
                and full[j] != gen[j] == chain[j][8]
                and j == d["first_change"]
                and d["changed"]
            )
        for action, record in zip(full, chain, strict=True):
            w, r, fa, fb, ga, gb, bound, gate, winner, n, ties, *tests = record
            assert action == w and fa >= fb >= 0 and 0 <= ga <= 1 and 0 <= gb <= 1
            assert 0 <= gate <= 1 and n >= 0 and ties >= 1
            if w == r:
                assert fa == fb and ga == gb and bound == 1
            else:
                assert (
                    gb > ga
                    and abs(((1 - bound) * (fa - fb)) - bound * (gb - ga)) < 1e-13
                )
            for t, switch in zip((0.25, 0.5, 0.75, 1), tests, strict=True):
                if abs(bound - t) > 1e-12:
                    assert bool(switch) == (t > bound)
            assert bool(tests[-1]) == (winner != w)
            totals["steps"] += 1
            totals["repeated_address"] += int(n > 1)
            totals["multiple_maxima"] += int(ties > 1)
            totals["available_address"] += int(n > 0)
        lo = min(x[6] for x in chain)
        assert lo == d["radius"] and (lo == 1 or d["changed"])
        assert d["departure"] == [any(y) for y in zip(*(x[11:] for x in chain))]
        totals["changes"] += int(full != gen)
        totals["at_boundary"] += int(lo == 1 and d["changed"])
    assert totals["steps"] == proposals["steps"]
    return dict(totals)


def sources(reservation):
    old = s.prior("inputs")
    photos = s.initial.read("photos", old["photos"])
    enrollment = s.initial.read("reservation", old["reservation"])
    labels = [
        orjson.loads(x)
        for x in c.check(s.initial.WIN, s.initial.LABELS).read_bytes().splitlines()
    ]
    for label, own, name in (
        ("typeset", enrollment, "enrolled.jsonl.gz"),
        ("screen", photos, "located.jsonl.gz"),
    ):
        for t in s.initial.rows(own, name):
            meta = labels[t["ordinal"]]
            assert (
                meta["segment_id"] == t["key"]
                and c.digest(meta["document_id"]) == t["group"]
            )
            assert (
                c.digest(meta["target"]) == t["target"]
                and c.digest(meta["source"]) == t["source"]
            )
            yield label, t["group"], [t["order"]], meta["source"], meta["target"], False
    manifest = {i["line"]: i for i in s.rows(reservation, "documents.jsonl.gz")}
    windows = defaultdict(list)
    for p in s.rows(reservation, "windows.jsonl.gz"):
        windows[p["group"]].append(p)
    for n, line in enumerate(c.check(s.WMT, s.WMT_SHA).open("rb")):
        v = orjson.loads(line)
        if (v["src_lang"], v["tgt_lang"]) != ("en", "zh_CN"):
            continue
        meta = manifest.pop(n)
        assert meta["hash"] == c.digest(line) and meta["group"] == c.digest(v["doc_id"])
        gs = windows.pop(meta["group"])
        source = printed(v["src_text"])
        cursor = 0
        for j, g in enumerate(gs):
            assert g["section"] == j and source[g["first"] : g["last"]] == g["prompt"]
            assert source[cursor : g["first"]] in ("", " ")
            cursor = g["last"]
        assert cursor == len(source)
        yield (
            "document",
            meta["group"],
            [g["id"] for g in gs],
            source,
            v["refs"]["refA"]["ref"],
            not meta["overlap"],
        )
    assert not manifest and not windows


def votes(verified, evaluation, selection, access, decoded):
    value = {r["id"]: r["grade"] for r in s.rows(evaluation, "assessment.jsonl.gz")}
    first = [v for v in s.rows(selection, "windows.jsonl.gz") if v["section"] == 0]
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
        for mode in ("full", "write"):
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


def totals(rows, meta):
    assert (
        len(rows) == meta["segments"]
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
    contrasts = meta["contrasts"]
    keys = {
        "earlier": ("write", "order"),
        "generator": ("generate", "order"),
        "source": ("full", "exchanged"),
    }
    if any(r["eligible"] for r in rows):
        keys.update({"digits_" + k: (k, "sequence") for k in ("generate", "write")})
    assert keys.keys() == contrasts.keys()
    for k, (a, col) in keys.items():
        chosen = [z for z in rows if col != "sequence" or z["eligible"]]
        actual = [
            r["methods"]["full"]["picture"][
                "sequence" if col == "sequence" else "order"
            ]
            - r["methods"][a]["picture"][col]
            for r in chosen
        ]
        xs = bootstrap(actual, [r["group"] for r in chosen])
        ys = [contrasts[k]["mean"], *contrasts[k]["ci"]]
        errors.extend(abs(x - y) for x, y in zip(xs, ys, strict=True))
    assert max(errors) < 1e-12
    return dict(contrasts=len(keys), error=max(errors))


def confirm(result):
    t, scr, d = [result["panels"][p] for p in PANELS]
    y = t["score"]["picture"]
    assert y["write"]["digits"] == 57 and y["write"]["sequences"] == 36
    goals = [
        y["full"]["sequences"] >= 36,
        scr["contrasts"]["earlier"]["ci"][0] > -0.025,
    ]
    other = [t["contrasts"]["digits_generate"]["ci"][0] > 0]
    for p in (t, d):
        z = p["score"]["picture"]["full"]
        goals.extend(
            [
                z["order"] >= 0.25,
                20 * z["complete"] >= 19 * z["parts"],
                p["contrasts"]["earlier"]["ci"][0] > 0,
                p["contrasts"]["source"]["ci"][0] > 0.12,
            ]
        )
        other.append(p["contrasts"]["generator"]["ci"][0] > -0.01)
    assert all(goals) == result["decision"]["eligible"]
    assert all(other) == result["decision"]["copy_gain"]
    return dict(
        passed=sum(goals), conditions=len(goals), ablation=sum(other), total=len(other)
    )


def main(pin):
    t, b = s.begin("audit", s.R / "audit.py", c.check(s.path("score"), pin))
    score = s.read("score", pin)
    assert score["seed"] == SEED and score["draws"] == 10000
    records = list(s.rows(score, "scores.jsonl.gz"))
    verified = s.read("verification", score["verification"])
    ballot = s.read("ballot", score["ballot"])
    assert ballot["verification"] == score["verification"]
    doc = s.read("outputs", verified["outputs"])
    assert ballot["outputs"] == score["outputs"] == verified["outputs"]
    family = s.read("reservation", verified["reservation"])
    decoded, test = readings(doc)
    paths = crossings(doc, decoded)
    lookup = {
        (r["panel"], r["id"], r["view"]): r["location"]
        for r in s.rows(doc, "use.jsonl.gz")
    }
    assert len(lookup) == doc["calls"]
    grades = votes(verified, ballot, family, lookup, decoded)
    check = recount(records, family, decoded, lookup, grades)
    panels = {
        k: totals([z for z in records if z["panel"] == k], score["panels"][k])
        for k in PANELS
    }
    unseen = [z for z in records if z["fresh"]]
    if unseen:
        panels["unmatched"] = totals(unseen, score["unmatched"])
    else:
        assert not score["unmatched"]
    confirmed = confirm(score)
    print(test, paths, check, confirmed, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        outputs=verified["outputs"],
        files={},
        panels=panels,
        paths=paths,
        strips=test,
        values=check,
        decision=score["decision"],
        recheck=confirmed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
