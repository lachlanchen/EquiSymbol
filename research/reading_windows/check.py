"""Recount all comparisons from the archived answers without fitting or inference."""

import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from research.answer_transfer import verify
from research.paired_support import grade as old
from research.paired_support import study as paired
from research.visual_reading.reserve import Print, encode

from . import emit
from . import grade as g
from . import study as s
from .pictures import INDEX
from .study import c

ARMS = ("frozen", "local", "joint", "general")


def collapse(x):
    return re.sub(r"\s+", "", x or "")


def reconstruct(data, runs, rows):
    """Score all fresh calls using direct masked pixel sums of physical evidence."""
    book = s.read("reserve", data["reserve"])
    methods = {k: s.rows(run, emit.files(k, "new")[0]) for k, run in runs.items()}
    fonts = {lang: Print(lang) for lang in s.LANG}
    n = 0
    for x, y in zip(s.rows(data, INDEX), s.rows(book, "answers.gz"), strict=True):
        assert x["id"] == y["id"] and y["absent"] == (not y["sites"])
        p = x["passage"]
        starts = x["windows"]
        page, rects = fonts[x["language"]].print(p)
        physical = {i for i, cell in enumerate(rects) if cell.ink.any()}
        legal = [set(range(a, b)) & physical for a, b in y["sites"]]
        words = {collapse(p[a:b]) for a, b in y["sites"]}
        words.discard("")
        for view in ("typed", "clean", "jpeg"):
            item = next(rows)
            h = c.digest(p if view == "typed" else encode(page, view))
            assert x["id"] == item["id"] and item["absent"] == y["absent"]
            assert (
                item["view"] == view
                and item["group"] == x["group"]
                and starts == item["nominal"]
            )
            assert item["language"] == x["language"]
            for arm in ARMS if view == "clean" else ARMS[:-1]:
                ans = next(methods[arm])
                assert (
                    ans["view"] == view
                    and ans["id"] == item["id"]
                    and ans["image"] == h
                )
                rec = item["readings"][arm]
                fail = bool(ans.get("failure"))
                if arm == "general":
                    z = ans.get("record", {})
                    cap = z.get("stop") == "cap"
                    ok = not fail and not cap and bool(z.get("valid"))
                    text = z.get("text")
                    decline = ok and text.strip() == "?"
                    offered = ok and not decline
                    hit = offered and collapse(text) in words
                    visible = False
                else:
                    ok = not fail
                    cap = False
                    decline = ok and ans["rank"] < ans["threshold"]
                    offered = ok and not decline
                    hit = ok and collapse(ans.get("spelling")) in words
                    if fail or y["absent"]:
                        visible = False
                    elif view == "typed":
                        visible = [ans["left"], ans["right"]] in y["sites"]
                    else:
                        selected = physical.intersection(
                            verify.crop_coverage(page.size, rects, ans["boxes"])
                        )
                        visible = bool(selected) and selected in legal
                assert rec == dict(
                    ok=ok,
                    failure=fail,
                    offered=offered,
                    declined=decline,
                    exact=hit,
                    location=visible,
                    cap=cap,
                    seconds=ans["elapsed"],
                    windows=len(ans.get("rows", [])),
                )
                n += 1
    assert next(rows, None) is None and all(
        next(r, None) is None for r in methods.values()
    )
    return n


def compare_interval(v, r, errors):
    assert len(v) == 10001
    lo, hi = np.percentile(v[1:], (2.5, 97.5), method="linear")
    delta = max(
        abs(float(v[0]) - r["value"]),
        abs(float(lo) - r["interval"][0]),
        abs(float(hi) - r["interval"][1]),
    )
    assert delta < 1.0e-8
    errors.append(delta)


def analyze(panel, observed, errors):
    if not observed:
        assert panel is None
        return
    docs = sorted(observed)
    n = len(docs)
    assert panel["n"] == n
    draw = np.random.Generator(np.random.PCG64(30261230)).choice(
        n, (10000, n), replace=True
    )
    systems = {}
    for arm, r in panel["methods"].items():
        counts = Counter()
        table = []
        for k in docs:
            p, m = (observed[k][flag][arm] for flag in (False, True))
            correct = int(p["exact"] and p["offered"])
            found = int(m["declined"])
            exact = int(p["location"] and p["offered"])
            duration = p["seconds"] + m["seconds"]
            counts.update(
                dict(
                    proposals=int(p["exact"]),
                    right=correct,
                    declined=found,
                    pairs=found * correct,
                    located=exact,
                    locations=int(p["location"]),
                    both_location=exact * found,
                    seconds=duration,
                )
            )
            for action in (p, m):
                counts.update(
                    dict(
                        offered=int(action["offered"]),
                        failed=int(action["failure"]),
                        empty=int(not action["ok"]),
                        capped=int(action["cap"]),
                        multiple=int(action["windows"] > 1),
                        multi_views=action["windows"],
                    )
                )
            table.append(
                [correct, found, found * correct, duration, exact, exact * found]
            )
        assert set(r["totals"]) == set(counts)
        assert all(
            math.isclose(counts[k], v, abs_tol=1.0e-9) for k, v in r["totals"].items()
        )
        a = np.asarray(table)
        means = np.vstack([a.mean(0), a[draw].mean(1)])
        x, y, both, seconds, loc, pair = means.T
        z = dict(
            answer=x, refusal=y, balanced=0.5 * (x + y), joint=both, elapsed=seconds * n
        )
        if arm != "general":
            z.update(location=loc, location_pair=pair)
            assert r["retention"] == (
                None
                if not counts["proposals"]
                else counts["right"] / counts["proposals"]
            )
            assert r["location_if_offered"] == (
                None if not counts["offered"] else counts["located"] / counts["offered"]
            )
        for key, v in z.items():
            compare_interval(v, r[key], errors)
        systems[arm] = z
    assert len(panel["paired"]) == len(systems) * (len(systems) - 1) // 2
    for name, r in panel["paired"].items():
        a, b = map(systems.get, name.split("-"))
        for key, d in r.items():
            v = b["elapsed"] / a["elapsed"] if key == "speed" else a[key] - b[key]
            compare_interval(v, d, errors)


def census(rows, panels, errors):
    review = defaultdict(lambda: defaultdict(dict))
    views = {}
    for x in rows:
        k = x["language"], x["view"]
        at = review[k][x["group"]]
        assert x["absent"] not in at
        at[x["absent"]] = x["readings"]
        if "nominal" in x:
            views.setdefault(x["group"], set()).add(x["nominal"] > 1)
    for (lang, image), group in review.items():
        panel = panels[lang][image]
        analyze(panel, group, errors)
        if views:
            for code, key in ((True, "multiple"), (False, "single")):
                analyze(
                    panel[key],
                    {k: v for k, v in group.items() if views[k] == {code}},
                    errors,
                )
            assert panel["part"] == sum(len(views[k]) == 2 for k in group)
    return sum(map(len, review.values()))


def again(doc, runs):
    refs, data, bound, src = g.verify_previous()
    cases = {r["id"]: r for r in paired.rows(refs, old.ITEMS)}
    files = {k: s.rows(runs[k], emit.files(k, "full")[0]) for k in s.ARMS}
    stats = defaultdict(Counter)
    num = 0
    for (key, v, p, ink), r in zip(
        old.layout(bound, src), s.rows(doc, g.STOCK), strict=True
    ):
        entry = cases[key]
        assert entry["absent"] == r["absent"] and key == r["id"] and v == r["view"]
        labels = {collapse(p[a:b]) for a, b in entry["sites"]} - {""}
        group = r["domain"] + "/" + v
        for arm, a in r["readings"].items():
            if arm == "frozen":
                saved = entry["answers"][v]
                assert (a["exact"], a["location"], a["offered"]) == (
                    saved["spelled"],
                    saved["exact"],
                    saved["accepted"]["paired"],
                )
            else:
                raw = next(files[arm])
                assert (
                    raw["id"] == key
                    and raw["view"] == v
                    and raw["passage"] == entry["passage"]
                )
                ok = not raw["failure"]
                assert a["offered"] == (ok and raw["released"]) and a["declined"] == (
                    ok and not raw["released"]
                )
                assert a["exact"] == (ok and collapse(raw.get("spelling")) in labels)
                if ok and labels:
                    measured = ink.covered(raw["boxes"])
                    assert a["location"] == (
                        bool(measured)
                        and measured
                        in [set(range(i, j)) & ink.visible for i, j in entry["sites"]]
                    )
                else:
                    assert not a["location"]
            stats[group, arm].update(
                dict(
                    proposed=int(a["exact"]),
                    shown=int(a["offered"]),
                    seconds=a["seconds"],
                    right=int(a["offered"] and a["exact"]),
                    located=int(a["offered"] and a["location"]),
                    available=int(a["location"]),
                    refused=int(entry["absent"] and a["declined"]),
                    failed=int(a["failure"]),
                )
            )
        num += 1
    assert all(next(seq, None) is None for seq in files.values()) and num == 23030
    for (key, arm), d in stats.items():
        target = doc["short"][key]["methods"][arm]
        assert all(d[k] == target[k] for k in d)
    clock = {x["id"]: x for x in paired.rows(refs, old.CLOCK)}
    assert len(clock) == 256
    for y in s.rows(doc, g.COMPARE):
        earlier = clock.pop(y["id"])
        assert y["absent"] == earlier["absent"] and y["group"] == earlier["page"]
        for arm, name in (("frozen", "reader"), ("general", "general")):
            r = y["readings"][arm]
            assert earlier[name] == r["seconds"] and earlier[name + "_hit"] == (
                r["offered"] and r["exact"]
            )
            assert earlier[name + "_no"] == r["declined"]
    assert not clock
    return num


def decision(doc):
    tables = {k: doc["studies"][k]["clean"] for k in ("en", "zh")}
    for name, decision in doc["decision"]["systems"].items():
        for k, table in tables.items():
            d = table["methods"][name]["totals"]
            n = table["n"]
            admit = (
                d["right"] + d["declined"] > n
                and d["proposals"] > 0
                and 4 * d["right"] >= 3 * d["proposals"]
                and 4 * min(d["right"], d["declined"]) >= n
            )
            assert admit == decision["release"][k]
            for source, key in (("new", "studies"), ("earlier", "times")):
                pair = doc[key][k]["clean"]["paired"][name + "-general"]
                fast = (
                    pair["speed"]["interval"][0] >= 100
                    and min(
                        pair[j]["interval"][0]
                        for j in ("balanced", "answer", "refusal")
                    )
                    > -0.05
                )
                assert fast == decision["speed"][source][k]
        assert decision["both"] == all(decision["release"].values())
        assert all(
            decision["hundred"][a] == all(v.values())
            for a, v in decision["speed"].items()
        )
    assert doc["decision"]["optional"] == doc["decision"]["systems"]["joint"]["both"]
    english = tables["en"]["multiple"]
    ok = bool(
        english and english["paired"]["joint-local"]["balanced"]["interval"][0] > 0
    )
    ok = ok and all(
        t["paired"]["joint-frozen"]["balanced"]["interval"][0] > 0
        for t in tables.values()
    )
    ok = ok and tables["zh"]["paired"]["joint-local"]["balanced"]["interval"][0] > -0.05
    assert ok == doc["decision"]["competition"]


def main(pin):
    t, b = s.begin(
        "check",
        *g.binds(),
        s.path("result"),
        s.R / "check.py",
        "research/answer_transfer/verify.py",
    )
    doc = s.read("result", pin)
    data, runs = g.inputs(doc["seal"])
    count = reconstruct(data, runs, s.rows(doc, g.FRESH))
    print("recovered", count, flush=True)
    errors = []
    total = census(s.rows(doc, g.FRESH), doc["studies"], errors)
    compressed = census(s.rows(doc, g.COMPARE), doc["times"], errors)
    decision(doc)
    print("intervals", len(errors), max(errors), flush=True)
    long = again(doc, runs)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        answers=count,
        matched_pairs=total,
        earlier_pairs=compressed,
        earlier=long,
        intervals=len(errors),
        max_drift=max(errors),
        decision=doc["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
