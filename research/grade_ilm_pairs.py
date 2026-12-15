"""Score complete original intervals, role switches, refusals, and neighboring biographies."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import sys
import fitz
import numpy as np

from radial.ilm import regions
from research import (
    audit_ilm_pairs as audit,
    emit_ilm_pairs as freeze,
    ilm_pair_pages as data,
    ilm_display_geometry as display,
)
from research.ilm_biography_data import read, write, check, sha, pack, unpack

FINAL = data.PUBLIC / "result.json"
ENROL = (292, 315)
N_DRAWS = 10000
FIRST = freeze.CLASSES[0]
LAST = freeze.CLASSES[-1]


def filename(split, kind):
    check(split in freeze.VIEWS and kind in ("outcomes", "rectangles"), "protected split")
    return data.DIRECTORY / f"{split}.{kind}.jsonl.gz"


def authorize(pin, proof):
    """Validate both cohorts, every frozen answer, and the complete score archives first."""
    z = audit.verified(pin, proof)
    summary = read(audit.FINAL)
    for split, n in zip(freeze.VIEWS, ENROL, strict=True):
        report = summary["counts"][split]
        check(report["logical"] == n * 32, "all original requests")
        count = 0
        visited = set()
        for row in unpack(freeze.path(split)):
            check(all(set(x) == set(freeze.CLASSES) for x in row["answers"].values()), "four arms")
            for mode, expected in row["scores"].items():
                check(sha(freeze.scores(row["page"], mode)) == expected, "frozen logits")
            for carrier in row["cells"].values():
                for digest in carrier["frames"]:
                    if digest not in visited:
                        check(
                            sha(freeze.OUTPUT / "pixels" / (digest + ".png")) == digest, "output carrier"
                        )
                        visited.add(digest)
            count += len(row["answers"])
        check(count == report["physical"], "all answers")
    return z


def references(pin, proof):
    cfg = authorize(pin, proof)
    stream = read(data.READY)
    owner = data.source
    src = owner.certified(stream["config"]["data"])
    pages = {}
    for split in freeze.VIEWS:
        p = owner.private(split, "references")
        check(src["files"][p.name] == sha(p), "source reference")
        pages[split] = list(unpack(p))
    refs = {}
    with fitz.open(owner.BOOK) as doc, display.trace_document(owner.BOOK) as trace:
        for split, subjects in zip(freeze.VIEWS, ENROL, strict=True):
            counts = Counter()
            new = [display.restore(doc[p["page"] - 1], p, counts, trace) for p in pages[split]]
            display.validate(counts)
            check(counts["date_cells"] == subjects * 4, "all four digits")
            refs[split] = (new, counts)
    return cfg, refs


def address(index, grid):
    if index < 0:
        return []
    return grid.slice(regions.Address(index // 32, index % 32 + 1)).tolist()


def locate(boxes, target):
    if not len(boxes):
        return False
    a, h, v = regions.overlap(data.source.bounds(boxes), target)
    return bool(v and min(a, h) >= 0.5)


def inside(boxes, points):
    return sum(any(left <= x < r and t <= y < b for left, t, r, b in boxes) for x, y in points)


def verdict(answer, request, entry, other, grid):
    if answer["stop"] != "complete":
        return {
            k: False
            for k in (
                "refused",
                "part_refusal",
                "date",
                "heading",
                "primary",
                "companion",
                "joint",
                "one",
                "strict",
                "both_reversed",
                "other",
                "one_wrong_person",
                "same_line",
            )
        }
    a, b = answer["positions"]
    missing = a == -2 and b == -2
    if request["role"] == "heading":
        a, b = b, a
    date = address(a, grid)
    heading = address(b, grid)
    g = locate(date, entry["date_box"])
    h = locate(heading, entry["heading_box"])
    local = a >= 0 and b >= 0 and int(grid.lines[a // 32]) == int(grid.lines[b // 32])

    def full(parts, key):
        dots = data.optics.centres(entry[key + "_cells"])
        return inside(parts, dots) == len(dots)

    strict = (
        g and h and full(date, "date") and full(heading, "heading") and not inside(date, entry["extra"])
    )
    reversed_roles = locate(date, entry["heading_box"]) and locate(heading, entry["date_box"])
    wrong = any(locate(date, x["date_box"]) and locate(heading, x["heading_box"]) for x in other)
    mixed = (g and any(locate(heading, x["heading_box"]) for x in other)) or (
        h and any(locate(date, x["date_box"]) for x in other)
    )
    return dict(
        refused=missing,
        part_refusal=(a < 0) != (b < 0),
        date=g,
        heading=h,
        primary=g if request["role"] == "date" else h,
        companion=h if request["role"] == "date" else g,
        joint=g and h,
        one=g or h,
        strict=bool(strict),
        both_reversed=reversed_roles,
        other=wrong,
        one_wrong_person=mixed,
        same_line=local,
    )


def page_rows(source, record, labels, grid, eligible):
    check(
        source["page"] == record["page"] == labels["page"] and source["group"] == labels["group"],
        "held page",
    )
    people = labels["entries"]
    by_id = {e["id"]: e for e in people}
    check(source["subjects"] == list(by_id), "entry order")
    visibility = {}
    for r in people:
        loc = data.optics.teacher(grid, r, r["extra"])
        visibility[r["id"]] = dict(
            reachable=bool(loc["date"]["hit"] and loc["heading"]["hit"]),
            heading=loc["heading"]["hit"],
            date=loc["date"]["hit"],
        )
    scores = {}
    for subject in source["queries"]:
        e = by_id[subject["id"]]
        others = [u for u in people if u["id"] != e["id"]]
        choices = record["answers"][subject["query"]]
        k = (e["id"], subject["form"], subject["view"], subject["role"])
        check(k not in scores, "unique case")
        scores[k] = {arm: verdict(choices[arm], subject, e, others, grid) for arm in freeze.CLASSES}
    for q in source["queries"]:
        e = by_id[q["id"]]
        key = q["id"], q["form"], q["view"], q["role"]
        donor = e["donor"]
        sibling = key[:-1] + ("date" if q["role"] == "heading" else "heading",)
        for arm, z in scores[key].items():
            change = z["joint"] and scores[sibling][arm]["joint"]
            two = None if donor is None else (z["joint"] and scores[(donor, *key[1:])][arm]["joint"])
            same_year = donor is not None and e["answer"] == by_id[donor]["answer"]
            yield dict(
                **q,
                **z,
                page=source["page"],
                group=source["group"],
                arm=arm,
                turns=change,
                two=two,
                new_year=e["answer"] not in eligible,
                different=None if same_year else two,
                optical=visibility[e["id"]]["reachable"],
            )


def passes(rows):
    return Counter(
        k
        for r in rows
        for k in (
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
        if r[k]
    )


def section(rows):
    stats = passes(rows)
    return dict(n=len(rows), counts=stats)


def outcomes(records):
    cells = defaultdict(list)
    bycase = defaultdict(dict)
    for r in records:
        k = f"{r['form']}/{r['view']}/{r['role']}"
        cells[k].append(r)
        bycase[r["id"]][k] = r
    family = {}
    for person, t in bycase.items():
        check(len(t) == 32, "paired questions")
        row = {}
        for name, forms in (("familiar", data.FAMILIAR), ("changed", (8, 9))):

            def extract(v, role=None):
                return [
                    t[f"{f}/{v}/{s}"] for f in forms for s in (data.KEYS if role is None else (role,))
                ]

            positive = extract("present")
            for k in (
                "joint",
                "date",
                "heading",
                "other",
                "one_wrong_person",
                "strict",
                "primary",
                "companion",
                "refused",
                "part_refusal",
                "one",
                "both_reversed",
                "same_line",
                "optical",
            ):
                row[name + "/" + k] = [sum(x[k] for x in positive), 4]
            for view in ("unnamed", "blank"):
                row[name + "/" + view] = [sum(x["joint"] for x in extract(view)), 4]
            row[name + "/absent"] = [sum(x["refused"] for x in extract("absent")), 4]
            row[name + "/turns"] = [sum(x["turns"] for x in extract("present", "date")), 2]
            for k in ("two", "different"):
                sub = [x for x in positive if x[k] is not None]
                row[name + "/" + k] = [sum(x[k] for x in sub), len(sub)]
            for k in ("new_year", "optical"):
                sub = [x for x in positive if x[k]]
                row[name + "/among_" + k] = [sum(x["joint"] for x in sub), len(sub)]
        family[person] = dict(group=positive[0]["group"], counts=row)
    return dict(by_view={k: section(z) for k, z in cells.items()}), family


def compare_via_families(values, seed):
    # Equal probabilities on whole connected components. Couple every arm
    # and language under each resample; aggregate denominators afterwards.
    groups = sorted(set(item["group"] for item in values[FIRST].values()))
    sizes = len(groups)
    ind = {v: j for j, v in enumerate(groups)}
    keys = list(next(iter(values[FIRST].values()))["counts"])
    rng = np.random.Generator(np.random.PCG64(seed))
    take = rng.integers(sizes, size=(N_DRAWS, sizes))
    weights = np.stack([np.bincount(idx, minlength=sizes) for idx in take]).astype(float)
    rates = {}
    contrasts = {}
    native = {}
    for arm in freeze.CLASSES:
        matrix = np.zeros((sizes, len(keys), 2))
        for entry in values[arm].values():
            matrix[ind[entry["group"]]] += np.asarray([entry["counts"][k] for k in keys])

        def totals(z):
            a, b = z[..., 0], z[..., 1]
            return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)

        sims = totals((weights @ matrix.reshape(sizes, -1)).reshape(N_DRAWS, len(keys), 2))
        sum_ = matrix.sum(axis=0)
        total = totals(sum_)
        equal = totals(matrix)
        rows = {}
        for j, name in enumerate(keys):
            z = equal[:, j]
            y = z[np.isfinite(z)]
            hits, n = map(int, sum_[j])
            rows[name] = dict(
                hits=hits,
                n=n,
                mean=float(total[j]) if n else None,
                groups=len(y),
                equal=float(y.mean()) if len(y) else None,
            )
            native[arm, name] = (total[j], sims[:, j])
        rates[arm] = rows

    def delta(z, left, right):
        a, y = native[left]
        b, x = native[right]
        both = np.isfinite(x) & np.isfinite(y)
        intervals = np.quantile((y - x)[both], [0.025, 0.975]).tolist() if both.any() else None
        contrasts[z] = dict(
            left=left,
            right=right,
            estimate=float(a - b) if np.isfinite(a - b) else None,
            ci=intervals,
            empty=int((~both).sum()),
        )

    for arm in (FIRST, LAST):
        for subset in ("familiar", "changed"):
            for ctl in ("unnamed", "blank"):
                delta(f"{arm}/{subset}/{ctl}", (arm, subset + "/joint"), (arm, subset + "/" + ctl))
    for key in keys:
        delta("main/" + key, (LAST, key), (FIRST, key))
        delta("decode/" + key, (freeze.CLASSES[1], key), (FIRST, key))
        delta("fit/" + key, (freeze.CLASSES[2], key), (FIRST, key))
        delta("after/" + key, (LAST, key), (freeze.CLASSES[2], key))
    ok = {}
    for arm in (FIRST, LAST):
        ok[arm] = bool(
            rates[arm]["familiar/joint"]["mean"] > 0.5
            and rates[arm]["familiar/absent"]["mean"] >= 0.80
            and contrasts[arm + "/familiar/unnamed"]["ci"][0] > 0
        )
    gain = bool(
        contrasts["main/familiar/turns"]["ci"][0] > 0
        and contrasts["main/familiar/absent"]["ci"][0] > -0.03
    )
    return dict(
        groups=sizes,
        seed=seed,
        draws=N_DRAWS,
        counts=rates,
        contrasts=contrasts,
        operational=ok,
        gain=gain,
    )


def decide(parts):
    advantage = all(parts[s]["comparison"]["gain"] for s in freeze.VIEWS)
    pass_ = {
        k: all(parts[s]["comparison"]["operational"][k] for s in freeze.VIEWS) for k in (FIRST, LAST)
    }
    return dict(
        advantage=advantage,
        eligible=pass_,
        preferred=LAST if advantage and pass_[LAST] else (FIRST if pass_[FIRST] else None),
    )


def run(pin, proof):
    t = data.optics.begin()
    check(
        not FINAL.exists() and not any(filename(k, "outcomes").exists() for k in freeze.VIEWS),
        "complete grades only",
    )
    cfg, held = references(pin, proof)
    data_pin = read(data.READY)["config"]["data"]
    eligible = {
        r["answer"] for p in data.source.inputs(data_pin, "fit", training=True) for r in p["entries"]
    }
    parts = {}
    for split, n, seed in zip(freeze.VIEWS, ENROL, (606282, 606283), strict=True):
        labels, metadata = held[split]
        _, pages = data.load(cfg["config"]["streams"], split)
        rows = []
        for page, reply, refs in zip(pages, unpack(freeze.path(split)), labels, strict=True):
            layout = None
            if page["n"]:
                with np.load(data.file(page["page"]), allow_pickle=False) as file:
                    check(sha(data.file(page["page"])) == page["file"], "layout hash")
                    layout = regions.Grid(file["boxes"], file["lines"])
            rows.extend(page_rows(page, reply, refs, layout, eligible))
        check(len(rows) == n * 32 * 4, "held panel")
        outcome = {}
        people = {}
        for arm in freeze.CLASSES:
            outcome[arm], people[arm] = outcomes(r for r in rows if r["arm"] == arm)
            check(len(people[arm]) == n, "people")
        comparison = compare_via_families(people, seed)
        answers = filename(split, "outcomes")
        addresses = filename(split, "rectangles")
        pack(answers, rows)
        pack(addresses, labels)
        parts[split] = dict(
            anchors=metadata,
            grades=sha(answers),
            references=sha(addresses),
            counts=outcome,
            comparison=comparison,
            n=len(rows),
        )
        print(split, comparison["groups"], comparison["contrasts"]["main/familiar/turns"], flush=True)
    verdict = decide(parts)
    check(cfg == audit.verified(pin, proof), "unchanged")
    write(
        FINAL,
        dict(
            freeze=pin,
            proof=proof,
            code=sha(Path(__file__)),
            splits=parts,
            decision=verdict,
            cost=data.optics.cost(t),
        ),
    )
    print(sha(FINAL), verdict)


if __name__ == "__main__":
    run(*sys.argv[1:])
