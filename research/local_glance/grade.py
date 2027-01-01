"""Compare the sealed answers with passage-level paired resampling."""

import sys
from zipfile import ZipFile
import numpy as np
from research.two_sided_ink import grade as previous
from research.paired_type import grade as ref
from research.stream_camera import grade as pixel
from . import emit as p, study as s
from .study import c

LOG = "grades.jsonl.gz"


def placed(entry, d, truth):
    if entry["group"] not in ("stream", "story", "transfer"):
        return None
    text = d["passage"]
    frame = (
        p.print_faces.centres(text, entry["view"].split("_")[0])
        if entry["group"] == "transfer"
        else previous.centres(
            text, entry["view"].split("_")[0], entry["group"] == "story"
        )
    )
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
            records, labels = docs[int(key in ("story", "displaced", "transfer"))]
            r = ref.once(entry, records, labels, z)
            truth = labels[entry["id"]]["targets"]
            credit = placed(entry, records[r["i"]], truth)
            yield dict(
                r,
                group=key,
                mode=entry["method"],
                placed=credit,
                observed=[a.get("original", {}).get("sha") for a in entry["events"]],
                replies=[a.get("answer", {}).get("sha") for a in entry["events"]],
            )


def whole(rows):
    info = ref.summarize(rows)
    info["located"] = (
        sum(sum(x["placed"]) for x in rows) if rows[0]["placed"] is not None else None
    )
    return info


def effects(rows):
    table = {}
    differences = {}
    index = {}
    for group, n in p.GROUPS.items():
        table[group] = {}
        for mode in p.MODES:
            cut = [r for r in rows if (r["group"], r["mode"]) == (group, mode)]
            values = {(r["i"], r["view"]): r for r in cut}
            views = sorted({v for i, v in values})
            ids = sorted({i for i, v in values})
            assert (
                len(ids) == n and len(views) == 2 and len(cut) == len(values) == 2 * n
            )
            index[group, mode] = [values[i, v] for i in ids for v in views]
            table[group][mode] = dict(
                all=whole(cut),
                views={v: whole([values[i, v] for i in ids]) for v in views},
            )
    for group, n in p.GROUPS.items():
        differences[group] = {}
        draws = np.random.default_rng(s.SEED).integers(n, size=(10000, n))
        reps = np.apply_along_axis(np.bincount, 1, draws, minlength=n)
        left = index[group, "look"]
        for control in ["dense", "shift"] + (["displaced"] if group == "story" else []):
            right = (
                index["displaced", "look"]
                if control == "displaced"
                else index[group, control]
            )
            pairs = list(zip(left, right, strict=True))
            assert all(
                a["i"] == b["i"] and (control == "displaced" or a["view"] == b["view"])
                for a, b in pairs
            )
            diff = np.stack([ref.indicators(a) - ref.indicators(b) for a, b in pairs])
            diff[:, -1] *= -1
            names = previous.NAMES
            if left[0]["placed"] is not None and control != "displaced":
                diff = np.column_stack(
                    [
                        diff,
                        [(sum(a["placed"]) - sum(b["placed"])) / 2 for a, b in pairs],
                    ]
                )
                names = (*names, "located")
            delta = diff.reshape(n, 2, -1).mean(1)
            result = np.vstack(
                [delta.mean(0), np.percentile(reps @ delta / n, [2.5, 97.5], axis=0)]
            ).T.tolist()
            record = dict(zip(names, result, strict=True))
            for k in ("observed", "replies"):
                record[k + "_changed"] = sum(
                    x != y for a, b in pairs for x, y in zip(a[k], b[k], strict=True)
                )
            flips = [
                int(x["exact"]) - int(y["exact"])
                for a, b in pairs
                for x, y in zip(a["events"], b["events"], strict=True)
            ]
            record.update(gains=flips.count(1), losses=flips.count(-1))
            differences[group][control] = record
    return table, differences


def decide(table, diff):
    def improves(g):
        return diff[g]["shift"]["exact"][1] > 0 and all(
            diff[g]["dense"][m][1] > 0 for m in ("exact", "located")
        )

    primary = (
        improves("story")
        and diff["story"]["dense"]["edit_reduction"][1] > 0
        and diff["story"]["displaced"]["exact"][1] > 0
    )
    safety = {}
    for g in p.GROUPS:
        if g == "displaced":
            continue
        z = table[g]["look"]["all"]
        safety["delivery_" + g] = z["completed"] >= 0.97 * z["answers"]
        if g != "story":
            safety["retain_" + g] = diff[g]["dense"]["exact"][1] > -0.03
    return dict(
        primary=primary,
        transfer=improves("transfer"),
        safety=safety,
        pending_recount=primary and all(safety.values()),
    )


def main(pin):
    proof = s.read("seal", pin)
    assert proof["counts"]["sessions"] == p.SESSIONS
    t, b = s.start(
        "result",
        s.R / "grade.py",
        *p.dependencies(),
        s.prior.R / "grade.py",
        pixel.s.R / "grade.py",
        c.check(s.path("seal"), pin),
        "research/reading_chain/grade.py",
        "research/writing_hands/grade.py",
        "research/two_questions/registered.py",
        ref.s.R / "grade.py",
        ref.e.source.s.R / "grade.py",
        c.check(ref.SHEET.OUT, ref.REFERENCE),
    )
    raw = s.read("read", proof["read"])
    rows = list(measure(raw, previous.sources()))
    assert len(rows) == p.SESSIONS
    table, diffs = effects(rows)
    s.save(
        "result",
        t,
        b,
        seal=pin,
        summary=table,
        differences=diffs,
        decision=decide(table, diffs),
        files={LOG: c.rows(s.W / LOG, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
