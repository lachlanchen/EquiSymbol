"""Open typed pictures after the joint closure. Only aggregates leave the workstation."""

from collections import Counter, defaultdict
from statistics import median
from time import perf_counter
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein

from radial.ilm.tokens import lexicon
from radial.ilm.paper import BookInput
from research.stream_exam_kit import load_rows, save_rows
from .observe import (
    CLOCKS,
    FREEZE,
    ROWS,
    ARMS,
    sources,
    stream,
    physical,
    visual,
    originals,
    check_row,
    verify_clocks,
    bindings,
)
from . import inventory as inv
from .inventory import PUBLIC, LOCAL, read, sha, write, bounds, receipt, paths

NOTE = PUBLIC / "result.json"
DETAIL = LOCAL / "grades.jsonl.gz"
SEED = 8126215
DRAWS = 10000
LANG = ("en", "zh")
FACES = ("regular", "ming")


def authorize(pin):
    assert pin and sha(FREEZE) == pin
    release = read(FREEZE)
    assert release["bindings"] == bindings(release["index"])
    assert release["source"] == inv.SOURCE and release["images"] == 1024
    assert sha(ROWS) == release["direct"] and sha(CLOCKS) == release["clocks"]
    assert sum(1 for _ in load_rows(ROWS, release["direct"])) == 1024
    return release


def edits(x, y):
    # Independent unit-cost dynamic program. Use an injective integer
    # encoding in the library implementation even for multi-byte keys.
    ids = {k: i for i, k in enumerate(dict.fromkeys([*x, *y]))}
    cost = int(Levenshtein.distance([ids[k] for k in x], [ids[k] for k in y]))
    prev = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        nxt = [i]
        for j, b in enumerate(y, 1):
            nxt.append(min(prev[j] + 1, nxt[-1] + 1, prev[j - 1] + (a != b)))
        prev = nxt
    assert prev[-1] == cost
    return cost


def grade(doc, case, goal, slot):
    assert len(goal) == case["size"] and len(goal) > 0 and visual(goal) == case["visual"]
    edits_by_arm = {}
    for arm in ARMS:
        inferred = stream(doc, arm, slot)
        if "absent" not in doc:
            assert visual(inferred) == doc[arm] and inferred
        else:
            assert not inferred
        edits_by_arm[arm] = edits(goal, inferred)
        assert (edits_by_arm[arm] == 0) == (goal == inferred)
    assert edits_by_arm["certified"] == edits_by_arm["exhaustive"]
    replies = [h["reply"] for h in doc.get("hits", []) if h["reply"] is not None]
    review = doc.get("review", {})
    return dict(
        i=doc["i"],
        family=case["family"],
        question=case["question"],
        language=LANG[case["language"]],
        face=case["face"],
        png=case["png"],
        n=len(goal),
        predicted=len(doc.get("hits", [])),
        absent="absent" in doc,
        edits=edits_by_arm,
        delta=(edits_by_arm["direct"] - edits_by_arm["certified"]) / len(goal),
        requested=review.get("requested", 0),
        empty=review.get("empty", 0),
        queries=len(replies),
        changed=review.get("total", 0),
        checked=sum(v["checked"] for v in replies),
        encoded=sum(v["encoded"] for v in replies),
        maximum_checked=max((v["checked"] for v in replies), default=0),
        ties=sum(v["certified"]["ties"] > 1 for v in replies),
        approximate_ties=sum(v["approximate"]["ties"] > 1 for v in replies),
        shortcut_wrong=sum(v["approximate"]["slot"] != v["certified"]["slot"] for v in replies),
        different_tie_count=sum(v["approximate"]["ties"] != v["certified"]["ties"] for v in replies),
        shortcut_changed=doc.get("approximate") != doc.get("certified"),
        minimum_slack=min((v["minimumSlack"] for v in replies), default=None),
    )


def opening(stop):
    release = authorize(stop)
    observed = list(load_rows(ROWS, release["direct"]))
    slot = physical((inv.BANK / "atlas").read_bytes())
    readings = list(sources.text_inputs())
    press = BookInput(press="trained")
    book = lexicon()
    roster = {}
    for meta, text in readings:
        if meta["split"] != "test":
            continue
        picture = book.alphabet.spelling.render(text.encode()).strip_labels()
        assert picture.fingerprint == meta["visual"]
        goal = [bytes.fromhex(g.digest) for g in picture.cells]
        assert goal == [bytes.fromhex(g.digest) for g in press.stream(text).cells]
        assert meta["question"] not in roster
        roster[meta["question"]] = (meta, goal)
    out = []
    seen = Counter()
    selection = []
    for (case, im), doc in zip(originals(), observed, strict=True):
        assert doc["i"] == len(out) and doc["png"] == case["png"]
        check_row(doc, im, slot, inv.N)
        meta, goal = roster[case["question"]]
        assert all(case[k] == v for k, v in meta.items())
        key = (case["language"], case["face"])
        seen[key] += 1
        selection.append(dict(selected=seen[key] <= 16))
        out.append(grade(doc, case, goal, slot))
    assert len(roster) == 512 and len(out) == 1024
    assert all(i == 2 for i in Counter(r["question"] for r in out).values())
    assert sha(FREEZE) == stop and sha(ROWS) == release["direct"]
    times = read(CLOCKS)
    verify_clocks(times, selection)
    return out, observed, times


def analysis(rows, keys, draw):
    groups = defaultdict(list)
    for x in rows:
        groups[x["family"]].append(x["delta"])
    assert sorted(groups) == keys
    family = np.array([np.mean(groups[k]) for k in keys])
    dist = np.mean(family[draw], axis=1)
    ci = np.quantile(dist, [0.025, 0.975])
    n = sum(q["n"] for q in rows)

    def panel(arm):
        a = np.array([q["edits"][arm] for q in rows])
        return dict(
            exact=int(np.sum(a == 0)),
            edits=int(a.sum()),
            reference_weighted=float(a.sum() / n),
            per_image=float(np.mean(a / [q["n"] for q in rows])),
        )

    amounts = {
        k: sum(q[k] for q in rows)
        for k in [
            "predicted",
            "requested",
            "empty",
            "queries",
            "changed",
            "checked",
            "encoded",
            "ties",
            "approximate_ties",
            "shortcut_wrong",
            "different_tie_count",
            "shortcut_changed",
            "absent",
        ]
    }
    return dict(
        images=len(rows),
        families=len(keys),
        reference=n,
        arms={arm: panel(arm) for arm in ARMS},
        direct_minus_certified=dict(mean=float(family.mean()), interval=ci.tolist()),
        gains=sum(r["delta"] > 0 for r in rows),
        losses=sum(r["delta"] < 0 for r in rows),
        exact_gains=sum(r["edits"]["direct"] > 0 == r["edits"]["certified"] for r in rows),
        exact_losses=sum(r["edits"]["direct"] == 0 < r["edits"]["certified"] for r in rows),
        maximum_checked=max(r["maximum_checked"] for r in rows),
        minimum_slack=min(
            (q["minimum_slack"] for q in rows if q["minimum_slack"] is not None), default=None
        ),
        **amounts,
    )


def outcomes(rows):
    keys = sorted({r["family"] for r in rows})
    assert len(rows) == 4 * len(keys)
    assert Counter((r["family"], r["face"], r["language"]) for r in rows) == Counter(
        (k, f, lang) for k in keys for f in FACES for lang in LANG
    )
    gen = np.random.Generator(np.random.PCG64(SEED))
    draw = gen.integers(0, len(keys), size=(DRAWS, len(keys)))
    groups = {"all": analysis(rows, keys, draw)}
    for options in (
        [[lang] for lang in LANG] + [[f] for f in FACES] + [[lang, f] for lang in LANG for f in FACES]
    ):
        sub = [x for x in rows if all(v in [x["language"], x["face"]] for v in options)]
        groups["_".join(options)] = analysis(sub, keys, draw)
    passed = groups["all"]["direct_minus_certified"]["interval"][0] > 0 and all(
        v["direct_minus_certified"]["mean"] >= -0.02 for v in groups.values()
    )
    return passed, groups


def clocks(speed, docs):
    r = {k: v for k, v in speed.items() if k != "measured"}
    r["totals"] = {k: sum(x.get(k, 0.0) for x in docs) for k in ("detection", "comparison", "client")}
    r["paired"] = []
    for arm in ("certified", "exhaustive"):
        rows = [z["calls"] for z in speed["measured"] if z["arm"] == arm]
        assert len(rows) == 5
        sec = [sum(k["seconds"] for k in run) for run in rows]
        r["paired"].append(
            dict(
                arm=arm,
                passes=sec,
                median=median(sec),
                encodings=[sum(k["encoded"] for k in run) for run in rows],
            )
        )
    r["exhaustive_over_certified"] = r["paired"][1]["median"] / r["paired"][0]["median"]
    return r


def main(pin):
    t = perf_counter()
    cg = bounds(8, False)
    if NOTE.exists() or DETAIL.exists():
        raise FileExistsError("Original grades already present")
    rows, docs, times = opening(pin)
    eligible, groups = outcomes(rows)
    release = authorize(pin)
    assert release["compared"] == groups["all"]["queries"]
    assert groups["all"]["predicted"] == release["crops"] and len(rows) == 1024
    save_rows(DETAIL, rows)
    doc = dict(
        schema="optical-family-recount-1",
        eligible=eligible,
        freeze=pin,
        index=release["index"],
        private=sha(DETAIL),
        bindings=paths(__file__, FREEZE, inv.INDEX),
        groups=groups,
        bootstrap=dict(seed=SEED, replicates=DRAWS, unit="family"),
        clocks=clocks(times, docs),
        resource=receipt(cg, t),
    )
    write(NOTE, doc)
    print("ELIGIBLE", eligible, sha(NOTE), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
