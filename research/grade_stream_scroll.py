"""Paired article estimates for two lengths of each original bilingual question."""

from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import sys
from time import perf_counter
import numpy as np
from research import audit_stream_scroll as audit
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

run = audit.run
ARMS = run.geom.ARMS
RESULT = run.PUBLIC / "result.json"
DETAIL = run.HERE / "marks.gz"
SCRIPT = "research/grade_stream_scroll.py"
SEED = 834822
R = 10000


def grade(ref, view):
    pos = ref["offset"]
    finish = pos + ref["paragraph_cells"]
    q, n = view["sizes"]
    values = {}
    sites = ref["all_widths"]
    for arm, x in view["arms"].items():
        left, right = x["left"], x["right"]
        exact = any((a, b) == (left, right) for a, b, _ in sites)
        place = pos <= left < right <= finish
        show = any(x["picture"] == p for _, _, p in sites)
        legal = 0 <= left < right <= n and right - left <= 96
        assert legal and (not exact or (place and show))
        values[arm] = dict(
            exact=exact,
            paragraph=place,
            ink=show,
            other=show and not place,
            hit=[left, right],
            after=left >= 960 - q,
            high=left >= 1024,
        )
    return values


def linked(labels, rows):
    order = {}
    for ref, r in zip(labels, rows, strict=True):
        assert all(ref[k] == r[k] for k in ("lang", "index", "view", "condition"))
        key = r["lang"], r["index"], r["view"]
        condition = r["condition"]
        if condition == "intact":
            assert key not in order
            q, n = r["sizes"]
            wanted = [(a, b) for a, b, _ in ref["all_widths"]]
            legal = [[a, b] for a, b in wanted if b - a <= 96]
            order[key] = dict(
                lang=key[0],
                index=key[1],
                view=key[2],
                id=ref["publisher"],
                doc=ref["doc"],
                passage=ref["paragraph"],
                sizes=[q, n],
                legal=legal,
                multiple=bool(wanted),
                long=q + n > 960,
                beyond=bool(legal) and all(b > 960 - q for _, b in legal),
                high=bool(legal) and all(a >= 1024 for a, _ in legal),
                geometry=r["geometry"],
            )
        assert condition not in order[key]
        order[key][condition] = grade(ref, r)
    assert all({"intact", "erased"} <= x.keys() for x in order.values())
    return list(order.values())


def intervals(articles, fields, reps=R):
    if not articles:
        return {}
    unique = {}
    numbers = np.array([unique.setdefault(a, len(unique)) for a in articles])
    table = np.asarray(list(fields.values()), dtype=float).T
    if len(table) != len(articles) or not np.isfinite(table).all():
        raise ValueError("Missing article observations")
    n = len(unique)
    totals = np.zeros((n, 1 + len(fields)))
    np.add.at(totals, numbers, np.column_stack((np.ones(len(table)), table)))
    gen = np.random.Generator(np.random.PCG64(SEED))
    draws = gen.integers(n, size=(reps, n))
    weights = np.bincount((draws + n * np.arange(reps)[:, None]).ravel(), minlength=n * reps).reshape(
        reps, n
    )
    raw = weights @ totals
    lower, upper = np.quantile(raw[:, 1:] / raw[:, :1], [0.025, 0.975], axis=0)
    return {
        k: dict(delta=float(m), ci=[float(a), float(b)])
        for k, m, a, b in zip(fields, table.mean(axis=0), lower, upper, strict=True)
    }


def with_contrasts(data):
    out = dict(data)
    # Keep prescribed orientation for the candidate, including lower limits.
    for a, b in combinations(data, 2):
        if b == "aligned":
            a, b = b, a
        out[a + " minus " + b] = np.array(data[a], int) - np.array(data[b], int)
    return out


def scores(rows, reps=R):
    if not rows:
        return dict(n=0)
    columns = {}
    totals = {}
    transitions = {}
    docs = [r["doc"] for r in rows]
    for name in ARMS:
        real = [r["intact"][name] for r in rows]
        same = np.array([int(t["exact"]) for t in real])
        hide = np.array([int(r["erased"][name]["exact"]) for r in rows])
        columns[name] = same
        columns[name + "-erased"] = hide
        totals[name] = {
            k: sum(v[k] for v in real) for k in ("exact", "ink", "paragraph", "other", "after", "high")
        }
        totals[name].update(
            erased=int(hide.sum()),
            changed=sum(r["intact"][name]["hit"] != r["erased"][name]["hit"] for r in rows),
        )
    for label, v in columns.items():
        d = columns["aligned"] - v
        transitions[label] = dict(
            gain=int((d > 0).sum()), loss=int((d < 0).sum()), common=int((columns["aligned"] * v).sum())
        )
    joint = [x["geometry"] for x in rows if x["geometry"]["shared"]]
    mass = sum(x["shared"] for x in joint)
    support = sum(x["rms"] ** 2 * x["shared"] for x in joint)
    return dict(
        n=len(rows),
        articles=len(set(docs)),
        acceptable=sum(bool(r["legal"]) for r in rows),
        multiple=sum(r["multiple"] for r in rows),
        locations_beyond_prefix=sum(r["beyond"] for r in rows),
        shared=mass,
        rms=(support / mass) ** 0.5 if mass else None,
        counts=totals,
        aligned=transitions,
        intervals=intervals(docs, with_contrasts(columns), reps),
    )


def bilingual(x, y, reps=R):
    columns = {}
    totals = {}
    for a, b in zip(x, y, strict=True):
        assert (a["doc"], a["id"], a["view"], a["passage"]) == (
            b["doc"],
            b["id"],
            b["view"],
            b["passage"],
        )
    for arm in ARMS:
        f, g = [np.array([r["intact"][arm]["exact"] for r in lang]) for lang in (x, y)]
        columns[arm] = f & g
        totals[arm] = dict(both=int((f & g).sum()), en=int((f & ~g).sum()), zh=int((~f & g).sum()))
    return dict(
        n=len(x),
        counts=totals,
        intervals=intervals([r["doc"] for r in x], with_contrasts(columns), reps),
    )


def pairs(rows, reps=R):
    """First disjoint pair per original paragraph, kept under both lengths."""
    index = defaultdict(list)
    for row in rows:
        if row["legal"]:
            index[(row["doc"], row["passage"])].append(row)
    groups = []
    chosen = []
    for (d, _), candidates in index.items():
        for a, b in combinations(candidates, 2):
            if all(x <= y or z <= w for w, x in a["legal"] for y, z in b["legal"]):
                groups.append(d)
                chosen.append((a, b))
                break
    if not chosen:
        return dict(n=0)
    values = {}
    counts = {}
    for label in ARMS:
        m = np.array([a["intact"][label]["exact"] and b["intact"][label]["exact"] for a, b in chosen])
        values[label] = m
        counts[label] = dict(
            both=int(m.sum()),
            repeated=sum(a["intact"][label]["hit"] == b["intact"][label]["hit"] for a, b in chosen),
            erased_same=sum(a["erased"][label]["hit"] == b["erased"][label]["hit"] for a, b in chosen),
        )
    return dict(
        n=len(chosen),
        articles=len(set(groups)),
        counts=counts,
        intervals=intervals(groups, with_contrasts(values), reps),
    )


def result(examples, short_match, reps=R):
    groups = {}
    shared = {}
    paired = {}
    calibration = {}
    usable = {"singleton_preservation": short_match}
    for view in run.VIEWS:
        langs = {}
        for lang in run.data.LANGS:
            panel = [r for r in examples if (r["lang"], r["view"]) == (lang, view)]
            langs[lang] = panel
            name = lang + "_" + view
            groups[name] = scores(panel, reps)
            for sub in ("long", "beyond", "high"):
                groups[name + "_" + sub] = scores([r for r in panel if r[sub]], reps)
            paired[name] = pairs(panel, reps)
            if view == "article":
                comp = groups[name]["intervals"]
                for control in ("mean", "confidence"):
                    calibration[lang + " versus " + control] = (
                        comp["aligned minus " + control]["ci"][0] > 0.0
                    )
                for control in ("prefix", "aligned-erased", "global"):
                    bound = -0.03 if control == "global" else 0.0
                    usable[lang + " versus " + control] = (
                        comp["aligned minus " + control]["ci"][0] > bound
                    )
        shared[view] = bilingual(langs["en"], langs["zh"], reps)
    return dict(
        panels=groups,
        bilingual=shared,
        questions=paired,
        checks=dict(calibration=calibration, extended=usable),
        decisions=dict(calibration=all(calibration.values()), extended=all(usable.values())),
    )


def main(freeze, previous, pin):
    cg = cpu()
    start = perf_counter()
    if not pin or sha(audit.CHECK) != pin or RESULT.exists() or DETAIL.exists():
        raise ValueError("Need verified outputs")
    verified = read(audit.CHECK)
    assert verified["bindings"] == audit.bind(freeze, previous)
    info, rows = run.frozen(freeze)
    records = linked(load_rows(audit.PRIVATE, verified["labels"]), rows)
    assert len(records) == 2 * 2 * run.data.N
    doc = result(records, info["totals"]["singletons"] == info["totals"]["same"])
    report = read(run.data.RESULT)
    for lang, x in report["sides"].items():
        for view in run.VIEWS:
            ref = x["counts"][view]
            t = doc["panels"][lang + "_" + view]
            assert (
                t["n"] == run.data.N
                and t["articles"] == 48
                and t["acceptable"] == x["counts"]["one_span"]
            )
            assert t["locations_beyond_prefix"] == ref["beyond_prefix"]
            assert doc["panels"][lang + "_" + view + "_long"]["n"] == ref["over"]
    ledger = save_rows(DETAIL, records)
    write(
        RESULT,
        dict(
            release=freeze,
            previous=previous,
            readback=pin,
            code=sha(SCRIPT),
            reps=R,
            seed=SEED,
            ledger=ledger,
            cost=receipt(cg, start),
            **doc,
        ),
    )
    print(sha(RESULT), doc["decisions"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
