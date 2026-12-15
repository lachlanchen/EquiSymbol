"""Independent physical and statistical recount from the two-field page archives.

The only numerical inputs are the received boxes, raw selected addresses, and
printed character positions. No neural model is restored to mark a prediction.
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

from research import ilm_pair_pages as course, emit_ilm_pairs as emit, audit_ilm_pairs as audit
from research.ilm_biography_data import check, read, write, sha, unpack
from research import grade_ilm_pairs as grade


OUT = course.PUBLIC / "recount.json"
ARMS = ("independent/independent", "independent/grouped", "grouped/independent", "grouped/grouped")
FIELDS = (
    "date",
    "heading",
    "primary",
    "companion",
    "joint",
    "one",
    "strict",
    "other",
    "one_wrong_person",
    "same_line",
    "both_reversed",
    "refused",
    "part_refusal",
    "optical",
)


def envelope(cells):
    if not cells:
        return None
    xx, yy, xx2, yy2 = zip(*cells)
    return min(xx), min(yy), max(xx2), max(yy2)


def pass_box(box, key):
    if box is None:
        return False
    a, b, c, d = box
    x, y, z, h = key
    cx = min(c, z) - max(a, x)
    cy = min(d, h) - max(b, y)
    if min(cx, cy) <= 0 or not b <= (y + h) / 2 < d:
        return False
    # 2I >= U iff 3I >= A+B. Horizontal condition is also checked.
    return 3 * cx >= c - a + z - x and 3 * cx * cy >= (c - a) * (d - b) + (z - x) * (h - y)


def contains(cells, x, y):
    for a, b, c, d in cells:
        if a <= x < c and b <= y < d:
            return True
    return False


def literals(cells, actual, extra=()):
    return all(contains(cells, (a + c) / 2, (b + d) / 2) for a, b, c, d in actual) and not any(
        contains(cells, *xy) for xy in extra
    )


def available(parts, lines, entry, role):
    # Exhaust every 1..32-cell window in a row that can straddle the target midline.
    x, y, z, h = entry[role + "_box"]
    target = (x, y, z, h)
    above = {line for line, (_, b, _, _) in zip(lines, parts, strict=True) if b <= (y + h) / 2}
    below = {line for line, (_, _, _, d) in zip(lines, parts, strict=True) if d > (y + h) / 2}
    relevant = above & below
    reachable = False
    for start, ((a, b, c, d), line) in enumerate(zip(parts, lines, strict=True)):
        if int(line) not in relevant:
            continue
        for stop in range(start, min(start + 32, len(parts))):
            if lines[stop] != line:
                break
            u, v, w, k = parts[stop]
            a, b, c, d = min(a, u), min(b, v), max(c, w), max(k, d)
            if pass_box((a, b, c, d), target):
                reachable = True
                if literals(
                    parts[start : stop + 1],
                    entry[role + "_cells"],
                    entry["extra"] if role == "date" else (),
                ):
                    return True, True
    return reachable, False


def physical(record, role, subject, others, parts, lines):
    if record["stop"] == "camera":
        check(not parts, "missing camera")
        return {k: False for k in FIELDS if k != "optical"}
    check(record["stop"] == "complete", "actual stop")
    d, h = record["positions"][:: 1 if role == "date" else -1]

    def boxes(i):
        if i == -2:
            return []
        j, k = divmod(i, 32)
        check(j >= 0 and j + k < len(parts) and lines[j] == lines[j + k], "legal response")
        return parts[j : j + k + 1]

    m, n = boxes(d), boxes(h)

    def matches(x, field, person=subject):
        return pass_box(envelope(x), person[field + "_box"])

    A, B = matches(m, "date"), matches(n, "heading")
    common = A and B
    return dict(
        date=A,
        heading=B,
        primary=(A, B)[role == "heading"],
        companion=(B, A)[role == "heading"],
        joint=common,
        one=A or B,
        refused=min(d, h) == max(d, h) == -2,
        part_refusal=sorted((d, h))[0] == -2 and max(d, h) >= 0,
        strict=common
        and literals(m, subject["date_cells"], subject["extra"])
        and literals(n, subject["heading_cells"]),
        same_line=bool(min(d, h) >= 0 and lines[d // 32] == lines[h // 32]),
        other=any(matches(m, "date", e) and matches(n, "heading", e) for e in others),
        one_wrong_person=any(
            (A and matches(n, "heading", e)) or (B and matches(m, "date", e)) for e in others
        ),
        both_reversed=matches(n, "date") and matches(m, "heading"),
    )


def replay(page, ledger, refs, layouts, trained):
    people = refs["entries"]
    check(page["page"] == refs["page"] == ledger["page"] and page["group"] == refs["group"], "leaf")
    check(page["subjects"] == [r["id"] for r in people], "people")
    parts, lines = layouts
    check(len(parts) == len(lines) == page["n"] and lines == sorted(lines), "pixels")
    ids = {r["id"]: r for r in people}
    cameras = {}
    exact = {}
    for i, r in enumerate(people):
        who = r["id"]
        check(
            r["donor"] == (None if len(people) == 1 else people[(i + 1) % len(people)]["id"]),
            "second subject",
        )
        for field in ("date", "heading"):
            check(envelope(r[field + "_cells"]) == tuple(r[field + "_box"]), "printed rectangle")
        check(len(r["date_cells"]) == 4, "digits")
        loc = [available(parts, lines, r, field) for field in ("date", "heading")]
        cameras[who] = all(p[0] for p in loc)
        exact[who] = all(p[1] for p in loc)
    rows = {}
    for item in page["queries"]:
        who, form, view, role = (item[k] for k in ("id", "form", "view", "role"))
        other = [r for r in people if r["id"] != who]
        for arm in ARMS:
            rec = ledger["answers"][item["query"]][arm]
            score = physical(rec, role, ids[who], other, parts, lines)
            key = (who, role, form, view, arm)
            check(key not in rows, "unique")
            rows[key] = dict(
                **item,
                page=page["page"],
                group=page["group"],
                arm=arm,
                new_year=ids[who]["answer"] not in trained,
                optical=cameras[who],
                **score,
            )
            check(
                (not score["strict"] or exact[who]) and (not score["joint"] or cameras[who]),
                "attainability",
            )
    for (k, role, form, v, m), rec in rows.items():
        other = ids[k]["donor"]
        reverse = rows[k, "date" if role == "heading" else "heading", form, v, m]
        turn = rec["joint"] and reverse["joint"]
        both = None if other is None else (rec["joint"] and rows[other, role, form, v, m]["joint"])
        change = None if other and ids[other]["answer"] == ids[k]["answer"] else both
        rec.update(turns=turn, two=both, different=change)
    check(len(rows) == len(people) * 128, "all inquiries")
    return list(rows.values()), cameras, exact


def events(r):
    tag = "familiar/" if r["form"] in (0, 7) else "changed/"
    view = r["view"]
    if view != "present":
        yield tag + view, r["refused"] if view == "absent" else r["joint"]
        return
    for key in FIELDS:
        yield tag + key, r[key]
    for key in ("two", "different"):
        if r[key] is not None:
            yield tag + key, r[key]
    if r["role"] == "heading":
        yield tag + "turns", r["turns"]
    for key in ("new_year", "optical"):
        if r[key]:
            yield tag + "among_" + key, r["joint"]


def statistics(records, report, seed):
    comp = report["comparison"]
    ordered = sorted({z["group"] for z in records})
    idx = {v: k for k, v in enumerate(ordered)}
    n = len(idx)
    check((n, seed, 10000) == (comp["groups"], comp["seed"], comp["draws"]), "resampling")
    rg = np.random.default_rng(seed)
    draw = rg.choice(n, size=(10000, n), replace=True)
    hist = defaultdict(Counter)
    table = defaultdict(lambda: np.zeros((n, 2), np.int64))
    for r in records:
        arm = r["arm"]
        key = arm, str(r["form"]) + "/" + r["view"] + "/" + r["role"]
        stats = hist[key]
        stats["size"] += 1
        for k in FIELDS:
            if r[k]:
                stats[k] += 1
        group = idx[r["group"]]
        for metric, ok in events(r):
            v = table[arm, metric]
            v[group, 1] += 1
            if ok:
                v[group, 0] += 1

    check(len(hist) == 128 and len(report["counts"]) == 4, "all cells")
    for (arm, key), stat in hist.items():
        raw = report["counts"][arm]["by_view"][key]
        check(stat.pop("size") == raw["n"] and dict(stat) == raw["counts"], "by inquiry")

    def compare(actual, wanted):
        if wanted is None:
            check(np.isnan(actual), "empty")
            return 0.0
        return float(np.max(np.abs(np.array(actual) - wanted)))

    drift = 0.0
    draws = {}
    observed = {}
    # Integer counts first, and simple indexed sums on the drawn components.
    totals = {}

    def quotient(a, b):
        return np.divide(a, b, out=np.full_like(b, np.nan, dtype=float), where=b > 0)

    for arm in ARMS:
        for name, row in comp["counts"][arm].items():
            key = arm, name
            hits, total = table[key].T
            num, den = int(hits.sum()), int(total.sum())
            check((num, den, int((total > 0).sum())) == (row["hits"], row["n"], row["groups"]), "totals")
            observed[key] = num / den if den else np.nan
            equal = np.nanmean(quotient(hits, total)) if den else np.nan
            drift = max(drift, compare(observed[key], row["mean"]), compare(equal, row["equal"]))
            u = total.tobytes()
            if u not in totals:
                totals[u] = total[draw].sum(1)
            draws[key] = quotient(hits[draw].sum(1), totals[u])
    check(len(draws) == len(table) == 4 * 44, "all statistics")
    pairs = {}
    for field in comp["counts"][ARMS[0]]:
        for prefix, a, b in [("main", 3, 0), ("decode", 1, 0), ("fit", 2, 0), ("after", 3, 2)]:
            pairs[prefix + "/" + field] = ((ARMS[a], field), (ARMS[b], field))
    for arm in (ARMS[0], ARMS[-1]):
        for branch in ("familiar/", "changed/"):
            for ctl in ("blank", "unnamed"):
                pairs[arm + "/" + branch + ctl] = ((arm, branch + "joint"), (arm, branch + ctl))
    check(set(pairs) == set(comp["contrasts"]), "contrast names")
    limits = {}
    for k, (a, b) in pairs.items():
        z = comp["contrasts"][k]
        check(tuple(z["left"]) == a and tuple(z["right"]) == b, "comparison")
        delta = draws[a] - draws[b]
        ok = delta[~np.isnan(delta)]
        check(10000 - len(ok) == z["empty"], "empty draws")
        ci = np.percentile(ok, [2.5, 97.5]) if len(ok) else np.nan
        drift = max(drift, compare(observed[a] - observed[b], z["estimate"]), compare(ci, z["ci"]))
        if len(ok):
            limits[k] = float(ci[0])
    check(drift < 1e-12, "paired interval")
    gain = limits["main/familiar/turns"] > 0 and limits["main/familiar/absent"] > -0.03
    op = {
        a: bool(
            observed[a, "familiar/joint"] > 0.50
            and observed[a, "familiar/absent"] >= 0.80
            and limits[a + "/familiar/unnamed"] > 0
        )
        for a in (ARMS[0], ARMS[-1])
    }
    check(op == comp["operational"] and gain == comp["gain"], "gate")
    return dict(
        groups=n,
        cell_counts=len(hist),
        rates=len(draws),
        paired=len(pairs),
        maximum=drift,
        gain=gain,
        operational=op,
    )


def recount(split, seed, gold, trained, result, streams):
    entry = gold["splits"][split]
    original = grade.filename(split, "rectangles")
    published = grade.filename(split, "outcomes")
    check(sha(original) == entry["references"] and sha(published) == entry["grades"], "sealed grades")
    pages = course.load(streams, split)[1]
    raw = unpack(emit.path(split))
    votes = unpack(published)
    rows = []
    roster = Counter()
    by_view = defaultdict(Counter)
    for page, leaf, answers in zip(pages, unpack(original), raw, strict=True):
        coords, lines = [], []
        if page["n"]:
            path = course.file(page["page"])
            check(sha(path) == page["file"], "grid")
            with np.load(path, allow_pickle=False) as a:
                coords = a["boxes"].tolist()
                lines = a["lines"].tolist()
        scores, hits, strict = replay(page, answers, leaf, (coords, lines), trained)
        roster.update(
            people=len(hits), pages=1, attainable=sum(hits.values()), clean=sum(strict.values())
        )
        for expected in scores:
            actual = next(votes)
            check(expected == actual, "grade disagreement")
            rows.append(expected)
            if expected["view"] == "present":
                arm = expected["arm"]
                tag = "familiar" if expected["form"] in (0, 7) else "changed"
                z = by_view[arm + "/" + tag]
                z.update(total=1, clean_possible=int(strict[expected["id"]]))
                for metric in ("strict", "joint", "date", "heading", "refused", "part_refusal", "other"):
                    if expected[metric]:
                        z[metric] += 1
                if not expected["optical"]:
                    z["no_pair"] += 1
                elif expected["strict"]:
                    z["complete_ink"] += 1
                elif expected["joint"]:
                    z["inexact_ink"] += 1
                elif expected["refused"]:
                    z["miss_refusal"] += 1
                elif expected["both_reversed"]:
                    z["miss_order"] += 1
                elif expected["other"]:
                    z["miss_person"] += 1
                elif expected["one"]:
                    z["miss_partner"] += 1
                else:
                    z["miss_both"] += 1
    check(next(votes, None) is None and len(rows) == roster["people"] * 128 == entry["n"], "full grades")
    check(sha(grade.FINAL) == result, "unchanged")
    return dict(
        rows=len(rows), enrolment=roster, inquiry=by_view, statistics=statistics(rows, entry, seed)
    )


def run(pin):
    check(pin and not OUT.exists() and sha(grade.FINAL) == pin, "external result")
    start = course.optics.begin()
    gold = read(grade.FINAL)
    check(gold["code"] == sha(Path(grade.__file__)), "grader")
    streams = audit.verified(gold["freeze"], gold["proof"])["config"]["streams"]
    data = read(course.READY)["config"]["data"]
    trained = {
        rec["answer"]
        for page in course.source.inputs(data, "fit", training=True)
        for rec in page["entries"]
    }
    splits = {
        s: recount(s, 606282 + j, gold, trained, pin, streams) for j, s in enumerate(("dev", "test"))
    }
    parts = [z["statistics"] for z in splits.values()]
    candidate, base = ARMS[-1], ARMS[0]
    gain = all(x["gain"] for x in parts)
    allowed = {a: all(x["operational"][a] for x in parts) for a in (base, candidate)}
    best = candidate if allowed[candidate] and gain else base if allowed[base] else None
    decision = dict(advantage=gain, eligible=allowed, preferred=best)
    check(decision == gold["decision"], "selection")
    write(
        OUT,
        dict(
            result=pin,
            code=sha(Path(__file__)),
            splits=splits,
            decision=decision,
            cost=course.optics.cost(start),
        ),
    )
    print(sha(OUT), decision)


if __name__ == "__main__":
    run(*sys.argv[1:])
