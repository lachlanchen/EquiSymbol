"""Score a frozen camera. The two fonts of a passage travel together."""

from functools import lru_cache
from zipfile import ZipFile
import sys
import numpy as np
from research.paired_type import grade as ref
from research.stream_camera import grade as pixel
from research.story_layout import reserve, printer
from research.reading_chain import grade as earlier
from . import emit as p, study as s
from .study import c

LOG = "scored.jsonl.gz"
OLD = "d01e8efdc694f7d8a522d38296e8e940b61fc585990509fa923905a6573eca98"
NAMES = (*ref.HEADS[:-1], "edit_reduction")
CONTRASTS = [
    ("counts", "forward"),
    ("dense", "forward"),
    ("product", "forward"),
    ("dense", "counts"),
    ("product", "counts"),
    ("product", "dense"),
]
PRIOR = ("stream", "en", "zh")


def sources():
    _, closure, _ = p.old.s.anchor()
    _, original, old_targets = earlier.hx.references(closure)
    manifest = reserve.s.read("source", s.STORY)
    fresh = reserve.inputs(manifest)
    targets = {
        row["id"]: row
        for row in s.c.consume(
            reserve.s.W / reserve.GOLD, manifest["files"][reserve.GOLD]
        )
    }
    assert len(fresh) == len(targets) == 226
    assert all(
        d["id"] in targets and len(targets[d["id"]]["targets"]) == 2 for d in fresh
    )
    return (original, old_targets), (fresh, targets)


@lru_cache(maxsize=8)
def centres(text, face, lines):
    layout, _, _ = printer.compose(text, face, lines)
    points = iter(layout)
    result = []
    for letter in text:
        if lines and letter == "\n":
            result.append((0, 0))
        else:
            x, y, char, f = next(points)
            assert char == letter or letter.isspace()
            a, b, h, v = f.getbbox(char, anchor="ls")
            result.append((x + (a + h) / 2, y + (b + v) / 2))
    assert next(points, None) is None
    return dict(boxes=result)


def placed(entry, d, truth):
    if entry["group"] not in ("stream", "story"):
        return None
    text = d["passage"]
    frame = centres(text, entry["view"].split("_")[0], entry["group"] == "story")
    out = []
    for e, targets in zip(entry["events"], truth, strict=True):
        ok = False
        if e["stop"] == "complete" and e["word"] is None:
            indices = pixel.positions(text, frame, e["boxes"])
            for i, j in targets:
                interest = {pos for pos in range(i, j) if not text[pos].isspace()}
                if interest and len(interest & indices) * 5 >= 4 * max(
                    len(indices), len(interest)
                ):
                    ok |= ref.evaluate(e["answer"]["text"], [text[i:j]], "zh")[0]
        out.append(bool(ok))
    return out


def measure(raw, docs):
    with ZipFile(s.file(raw, p.ZIP)) as z:
        for entry in s.rows(raw, p.LOG):
            key = entry["group"]
            records, labels = docs[int(key in ("story", "displaced"))]
            r = ref.once(entry, records, labels, z)
            truth = labels[entry["id"]]["targets"]
            credit = placed(entry, records[r["i"]], truth)
            yield dict(
                r,
                group=key,
                mode=entry["method"],
                placed=credit,
                replies=[a.get("answer", {}).get("sha") for a in entry["events"]],
            )


def whole(rows):
    info = ref.summarize(rows)
    info["located"] = (
        sum(sum(x["placed"]) for x in rows) if rows[0]["placed"] is not None else None
    )
    return info


def effects(rows):
    summary = {}
    differences = {}
    design = {}
    rng = np.random.default_rng(s.SEED)
    for group, n in p.GROUPS.items():
        summary[group] = {}
        differences[group] = {}
        if group == "displaced":
            continue
        sample = np.apply_along_axis(
            np.bincount, 1, rng.integers(n, size=(10000, n)), minlength=n
        )
        design[group] = sample
    matrix = {}
    for group, n in p.GROUPS.items():
        for method in p.MODES:
            cut = [q for q in rows if q["group"] == group and q["mode"] == method]
            ids = sorted({q["i"] for q in cut})
            face = sorted({q["view"] for q in cut})
            index = {(q["i"], q["view"]): q for q in cut}
            assert len(cut) == len(index) == n * 2 and len(ids) == n and len(face) == 2
            summary[group][method] = dict(
                all=whole(cut),
                views={f: whole([x for x in cut if x["view"] == f]) for f in face},
            )
            matrix[group, method] = np.stack(
                [
                    np.mean([ref.indicators(index[k, f]) for f in face], axis=0)
                    for k in ids
                ]
            )
    for group, n in p.GROUPS.items():
        if group == "displaced":
            continue
        for first, last in CONTRASTS + (
            [(m, "displaced") for m in p.MODES] if group == "story" else []
        ):
            second = ("displaced", first) if last == "displaced" else (group, last)
            diff = matrix[group, first] - matrix[second]
            diff[:, -1] *= -1
            draws = design[group] @ diff / n
            results = np.vstack(
                [diff.mean(0), np.percentile(draws, [2.5, 97.5], axis=0)]
            ).T.tolist()
            diff_record = dict(zip(NAMES, results, strict=True))
            if last != "displaced":
                left = [x for x in rows if x["group"] == group and x["mode"] == first]
                right = [x for x in rows if x["group"] == group and x["mode"] == last]
                changed = gains = losses = 0
                for x, y in zip(left, right, strict=True):
                    assert (x["i"], x["view"]) == (y["i"], y["view"])
                    changed += sum(
                        a != b for a, b in zip(x["replies"], y["replies"], strict=True)
                    )
                    for a, b in zip(x["events"], y["events"], strict=True):
                        gains += int(a["exact"] and not b["exact"])
                        losses += int(b["exact"] and not a["exact"])
                assert (
                    gains - losses
                    == summary[group][first]["all"]["hits"]
                    - summary[group][last]["all"]["hits"]
                )
                diff_record.update(changed=changed, gains=gains, losses=losses)
            differences[group][first + "-" + last] = diff_record
    return summary, differences


def decide(table, diff):
    results = {}
    for m in s.NEW:
        v = diff["story"]
        primary = v[m + "-forward"]
        comp = v[m + "-counts"]
        checks = dict(
            exact=primary["exact"][1] > 0,
            edits=primary["edit_reduction"][1] > 0,
            displaced=v[m + "-displaced"]["exact"][1] > 0,
        )
        for group in PRIOR:
            checks["retain_" + group] = diff[group][m + "-forward"]["exact"][0] >= -0.03
        for group in ("story", *PRIOR):
            x = table[group][m]["all"]
            checks["delivery_" + group] = x["completed"] >= 0.97 * x["answers"]
        results[m] = dict(
            checks=checks,
            qualified=all(checks.values()),
            beats_counts=comp["exact"][1] > 0 and comp["edit_reduction"][1] > 0,
        )
    enough = diff["story"]["product-dense"]["exact"][1] > -0.02
    dense = results["dense"]["qualified"]
    product = results["product"]["qualified"]
    selected = (
        "product" if product and (not dense or enough) else "dense" if dense else None
    )
    return dict(methods=results, close=enough, selected=selected)


def previous(values):
    baseline = p.old.s.read("result", OLD)
    old = {
        (q["id"], q["view"]): q["events"]
        for q in p.old.s.rows(baseline, earlier.LOG)
        if q["group"] in PRIOR and q["mode"] == "forward"
    }
    n = 0
    for v in values:
        if v["group"] in PRIOR and v["mode"] == "forward":
            e = old.pop((v["id"], v["view"]))
            assert e == v["events"]
            n += len(e)
    assert n == 1536 and not old
    return n


def main(pin):
    proof = s.read("seal", pin)
    assert proof["verified"] and proof["counts"]["sessions"] == p.SESSIONS
    t, b = s.begin(
        "result",
        c.check(s.path("seal"), pin),
        "research/reading_chain/grade.py",
        "research/writing_hands/grade.py",
        "research/two_questions/registered.py",
        ref.s.R / "grade.py",
        ref.e.source.s.R / "grade.py",
        c.check(ref.SHEET.OUT, ref.REFERENCE),
        p.old.s.path("result"),
    )
    raw = s.read("read", proof["read"])
    rows = list(measure(raw, sources()))
    assert len(rows) == p.SESSIONS
    n = previous(rows)
    summary, diff = effects(rows)
    files = {LOG: c.rows(s.W / LOG, rows)}
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        summary=summary,
        differences=diff,
        decision=decide(summary, diff),
        files=files,
        prior_answers=n,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
