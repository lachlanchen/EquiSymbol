"""Measure recognition and answer selection separately across whole screenshots."""

from zipfile import ZipFile
import sys
import numpy as np
from research.document_eye import atlas, correspond, evidence, grade as scoring
from . import study as h, write as w
from .study import z, c

GRADES = "marks.jsonl.gz"
ROWS = ("lcs", "normalized", "literal", "address", "bag")
OPTICS = ("first", "five")
DECISIONS = ("screen", "neighbors")


def inputs(pin):
    stamp = h.record("seal", pin)
    assert stamp["verified"]
    rec = h.record("write", stamp["write"])
    assert stamp["reservation"] == rec["reservation"] and stamp["files"] == rec["files"]
    doc, panels = h.units(stamp["reservation"])
    for key in rec["files"]:
        h.file(rec, key)
    assert set(panels) == set(stamp["panels"]) == set(h.SETS)
    for name, (rows, _) in panels.items():
        assert stamp["panels"][name]["actions"] == len(rows) * len(w.ACTIONS)
        assert stamp["panels"][name]["readings"] == len(rows) * len(w.MODES)
    return rec, doc, panels


def optical(page, unit, target):
    valid = target[atlas.valid(target, *unit["size"])]
    assignments = correspond.align(page["coords"], valid)
    take = assignments >= 0
    labels = np.full(len(assignments), -1, dtype=np.int32)
    labels[take] = valid[assignments[take], 4].astype(int)
    hit = np.zeros(len(assignments), bool)
    hit[take] = valid[assignments[take], 5].astype(bool)
    keep = labels >= 0
    y = labels[keep]
    details = dict(
        sites=len(labels),
        known=len(y),
        matched=int(take.sum()),
        required=int(target[:, 5].sum()),
        available=int(hit.sum()),
    )
    baseline = page["mark"][keep, :5]
    old = baseline[:, 0] == y
    cut = (baseline == y[:, None]).any(1)
    cameras = {}
    for kind in w.CAMERAS:
        table = page[kind][keep]
        selected = w.neighbors.winners(table)
        first = selected == y
        top = (table[:, :5] == y[:, None]).any(1)
        cameras[kind] = dict(
            first=int(first.sum()),
            five=int(top.sum()),
            change=int((selected != baseline[:, 0]).sum()),
            gain=int((first & ~old).sum()),
            lost=int((~first & old).sum()),
            outside=int((first & ~cut).sum()),
            missed=int((~top & cut).sum()),
            promoted=int((top & ~cut).sum()),
            answer=int((first & hit[keep]).sum()),
        )
    return hit, details, cameras


def evaluate(rec, doc, key, units):
    ids, _ = atlas.names()
    records = h.rows(rec, w.ledger(key))
    targets = scoring.truth(doc, units)
    with ZipFile(h.file(rec, w.photos(key))) as archive:
        for i, (record, unit) in enumerate(zip(records, units, strict=True)):
            assert record["index"] == i and unit["sha"] == record["source"]
            arrays, sha = evidence.load(archive, i)
            assert sha == record["arrays"]
            target = targets[i]
            aligned = atlas.sites(ids, target)
            membership, details, cameras = optical(arrays, unit, aligned)
            full = "".join(target["answer"])
            grades = {}
            for k, (act, _) in w.MODES.items():
                sent = record["delivered"][act]
                sites = sent["sites"]
                text = record["readings"][k]
                assert (sent["stop"] == "complete") == bool(sites) == bool(text)
                credit = int(membership[sites].sum()) if sent["page"] == i else 0
                grades[k] = scoring.evaluate(
                    text, full, credit, len(sites), details["required"]
                )
                grades[k].update(frame=sent["identity"], stop=sent["stop"])
            yield dict(
                panel=key,
                index=i,
                source=unit["sha"],
                question=unit["ink"],
                reference=c.digest(full),
                details=details,
                cameras=cameras,
                grades=grades,
            )


def coupled(rows, names, fields, contrasts, section):
    m = np.array(
        [[[r[section][k][f] for f in fields] for k in names] for r in rows], dtype="d"
    )
    denominator = len(rows)
    if section == "cameras":
        n = np.array([r["details"]["known"] for r in rows])
        m = m[n > 0] / n[n > 0, None, None]
    assert len(m) and np.isfinite(m).all() and m.min() >= 0 and m.max() <= 1
    summary = {
        k: dict(zip(fields, col.tolist(), strict=True))
        for k, col in zip(names, m.mean(0), strict=True)
    }
    differences = np.stack(
        [m[:, names.index(a)] - m[:, names.index(b)] for a, b in contrasts], axis=1
    )
    rng = np.random.Generator(np.random.PCG64(h.DRAWS))
    samples = []
    for _ in range(100):
        x = rng.integers(0, len(m), size=(100, len(m)))
        mult = np.zeros((100, len(m)), np.float64)
        np.add.at(mult, (np.arange(100)[:, None], x), 1.0)
        samples.append(
            (mult @ differences.reshape(len(m), -1) / len(m)).reshape(
                100, *differences.shape[1:]
            )
        )
    lower, upper = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    out = {}
    for j, (a, b) in enumerate(contrasts):
        delta = differences[:, j].copy()
        out.setdefault(a, {})[b] = {
            f: dict(
                mean=float(delta[:, k].mean()),
                low=float(lower[j, k]),
                high=float(upper[j, k]),
                gain=int((delta[:, k] > 1e-12).sum()),
                loss=int((delta[:, k] < -1e-12).sum()),
            )
            for k, f in enumerate(fields)
        }
    return dict(total=denominator, n=len(m), mean=summary, paired=out)


def summary(rows):
    main = [
        (candidate, base)
        for candidate in h.ARMS
        for base in ("isolated", "page", "near")
    ]
    main += [
        ("context", "local"),
        ("predict", "local"),
        ("predict", "context"),
        ("code", "predict"),
    ]
    main += [("move_" + a, k) for a in w.CAMERAS[1:] for k in (a, "isolated")]
    main += [("move_predict", control) for control in ("other_p", "other_q")]
    main += [
        ("move_code", "move_predict"),
        ("near", "page"),
        ("move_predict", "move_near"),
    ]
    optics = [(name, "mark") for name in w.CAMERAS[1:]]
    optics += [
        ("context", "local"),
        ("predict", "context"),
        ("predict", "near"),
        ("code", "predict"),
    ]
    performance = coupled(rows, list(w.MODES), ROWS, main, "grades")
    visual = coupled(rows, list(w.CAMERAS), OPTICS, optics, "cameras")
    sums = {k: sum(r["details"][k] for r in rows) for k in rows[0]["details"]}
    visual["sum"] = {
        k: {
            field: sum(r["cameras"][k][field] for r in rows)
            for field in rows[0]["cameras"][k]
        }
        for k in w.CAMERAS
    }
    performance["count"] = {
        k: {
            field: sum(r["grades"][k][field] for r in rows)
            for field in ("literal", "normalized", "sites", "correct")
        }
        for k in w.MODES
    }
    return dict(n=len(rows), marks=sums, answers=performance, vision=visual)


def decide(panels, storage):
    split = {}
    for name, d in panels.items():
        a = d["answers"]["paired"]
        b = d["vision"]["paired"]

        def good(right, *left, field="lcs", cut=0.0):
            return all(a[right][k][field]["low"] > cut for k in left)

        code = (
            good("code", "predict", cut=-0.01)
            and b["code"]["predict"]["first"]["low"] > -0.01
        )
        read = (
            good("predict", "isolated", "page")
            and min(a["predict"][k]["normalized"]["mean"] for k in ("isolated", "page"))
            >= -0.01
        )
        move = good("move_predict", "predict") and good(
            "move_predict", "predict", field="address"
        )
        split[name] = dict(
            transcribe=read,
            relocate=move,
            context=good("context", "local"),
            predict=good("predict", "context"),
            code_quality=code,
        )
    overall = {k: all(split[name][k] for name in DECISIONS) for k in split["screen"]}
    overall.update(
        change_selection=overall["transcribe"] and overall["relocate"],
        use_code=storage["saves"] and overall["code_quality"],
    )
    return dict(panel=split, eligible=DECISIONS, overall=overall)


def cost(rec):
    saved = {k: h.record(k, p) for k, p in rec["fits"].items()}
    n = saved["predict"]["parameters"]["bank"]
    assert all(d["parameters"]["bank"] == n for d in saved.values())
    assert n == 7900 * 96
    # The installed camera needs its old directions to read the question
    # and to return the isolated transcription, whichever student is active.
    # Exclude serialization headers when comparing parameter payloads.
    sizes = {k: d["parameters"]["serving"] * 4 for k, d in saved.items()}
    return dict(
        branch_bytes=sizes,
        training_files={k: d["bytes"] for k, d in saved.items()},
        shared_directions=n,
        standalone_direction_bytes=n * 4,
        saves=sizes["code"] < sizes["predict"],
        model=rec["about"],
    )


def main(pin):
    start, b = h.start(
        "result",
        h.R / "grade.py",
        h.path("seal"),
        h.path("write"),
        h.R / "seal.py",
        z.R / "grade.py",
        z.R / "correspond.py",
        *w.contract(),
    )
    rec, doc, groups = inputs(pin)
    rows = {}
    for name, (units, _) in groups.items():
        rows[name] = list(evaluate(rec, doc, name, units))
        assert len(rows[name]) == len(units)
        print(name, len(rows[name]), flush=True)
    data = [row for group in rows.values() for row in group]
    assert len(set(row["source"] for row in data)) == len(data)
    files = {GRADES: c.rows(h.W / GRADES, data)}
    assert list(h.rows(dict(files=files), GRADES)) == data
    panels = {k: summary(sub) for k, sub in rows.items()}
    storage = cost(rec)
    verdict = decide(panels, storage)
    print(verdict, flush=True)
    h.finish(
        "result",
        start,
        b,
        seal=pin,
        panels=panels,
        storage=storage,
        files=files,
        decision=verdict,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
