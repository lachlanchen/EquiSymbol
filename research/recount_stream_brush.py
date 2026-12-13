"""Separate character transfer tally, including exact cluster resampling and the six exclusions."""

from collections import Counter
import sys
import time
import numpy as np
from research.stream_exam_kit import load_rows
from research.stream_legend import ROOT, EVIDENCE, read, write, sha
from research.emit_stream_inline import cpu, receipt

FOLDER = "handwriting/transfer"
BASE = ROOT / FOLDER
OUT = EVIDENCE / FOLDER / "reading"
RESULT = OUT / "result.json"
AUDIT = OUT / "verification.json"
EXPORT = ROOT / "handwriting/character/export"
CODES = ["camera", "old", "direct", "nested32", "nested64", "nested128", "selected", "declared", "moved"]
NAMES = {"篆书": "seal", "隶书": "clerical"}


def replicate(clean, axis, results):
    pairs = [("selected", k) for k in ("camera", "old", "direct", "moved")] + [
        ("declared", k) for k in ("camera", "old")
    ]
    labels = {v: j for j, v in enumerate(sorted({x[axis] for x in clean}))}
    n = len(labels)
    direct = np.array([[int(z["right"][l]) - int(z["right"][r]) for l, r in pairs] for z in clean])
    groups = np.array([labels[z[axis]] for z in clean])
    table = np.stack(
        [np.bincount(groups, weights=metric) for metric in direct.T] + [np.bincount(groups)], axis=0
    )
    draws = np.random.Generator(np.random.PCG64(73621))
    proportions = []
    # Repeat totals by counts in the resampled groups. Different order of additions.
    for batch in range(50):
        hist = np.array([np.bincount(ids, minlength=n) for ids in draws.integers(0, n, size=(200, n))])
        reduced = hist @ table.T
        proportions.append(reduced[:, :-1] / reduced[:, [-1]])
    limits = np.quantile(np.concatenate(proportions), [0.025, 0.975], axis=0)
    for t, (l, r) in enumerate(pairs):
        actual = results["contrasts" if l == "selected" else "declared_contrasts"][axis][r]
        v = direct[:, t]
        assert (
            dict(
                n=len(clean),
                groups=n,
                point=float(v.sum() / len(clean)),
                gain=int((v == 1).sum()),
                loss=int((v == -1).sum()),
                interval=limits[:, t].tolist(),
            )
            == actual
        )
    return len(pairs)


def compare(arm, seq):
    v = dict(n=len(seq), hands=len({x["hand"] for x in seq}), heads=len({x["c"] for x in seq}))
    v.update(
        {
            k: sum(x[k] for x in seq)
            for k in (
                "issued",
                "group",
                "listed",
                "previously",
                "prior_camera",
                "carried",
                "available_stage",
                "stage_correct",
                "selective_camera",
                "rotated_to_same",
            )
        }
    )
    for k in ("right", "five"):
        v[k] = dict(Counter({label: sum(x[k][label] for x in seq) for label in seq[0][k]}))
    assert arm == v


def recount(group, rows, entries, scores, est, names, old, t):
    n = len(rows)
    assert n == len(entries) == len(scores)
    swaps = 0
    accepted = 0
    for i, (meta, record, v) in enumerate(zip(rows, entries, scores, strict=True)):
        y = meta["c"]
        j = next(k % n for k in range(i + 1, i + n) if rows[k % n]["shape"] != meta["shape"])
        swaps += rows[j]["c"] == y
        assert group == v["cohort"] and y == v["c"] and v["source"] == record["file"] == meta["sha"]
        a = record["reading"]
        b = record["prior"]
        assert (
            meta["rgba"] == a["rgba"] == b["visual"]["rgba"]
            and meta["size"] == a["size"] == b["visual"]["size"]
        )
        assert a["guesses"] == record["nested"]["128"]
        take = not a["group"] and a["confidence"] >= t
        accepted += take
        assert a["text"] == (a["guesses"][0] if take else None)
        assert a["guesses"][0] == record["fp64"] == record["linear"]
        predictions = [
            [b["text"]],
            b["diagnostic"],
            record["direct"],
            *(record["nested"][str(w)] for w in (32, 64, 128)),
            a["guesses"],
            [a["text"]],
            entries[j]["reading"]["guesses"],
        ]
        assert v["right"] == {code: q[0] == y for code, q in zip(CODES, predictions, strict=True)}
        assert v["five"] == {
            code: y in q for code, q in zip(CODES, predictions, strict=True) if len(q) == 5
        }
        assert (meta["clean"], meta["hand"], meta["kind"], meta["grade"]) == (
            v["clean"],
            v["hand"],
            v["kind"],
            v["condition"],
        )
        assert (v["issued"], v["listed"], v["previously"], v["group"]) == (
            take,
            y in names,
            y in old,
            a["group"],
        )
        assert v["stage_correct"] == (meta["kind"] in NAMES and NAMES[meta["kind"]] == b["category"])
        assert v["selective_camera"] == (y == b["strict"]) and v["carried"] == b["visual"]["retained"]
        assert v["prior_camera"] == b["original"] and v["rotated_to_same"] == (
            predictions[-1][0] == a["guesses"][0]
        )
    assert swaps == est["label_collisions"]
    clean = [x for x in scores if x["clean"]]
    compare(est["primary"], clean)
    compare(est["complete"], scores)
    for k, v in est["by"].items():
        field, target = k.split("=", 1)
        compare(v, [q for q in scores if str(q[field]) == target])
    contrasts = sum(replicate(clean, key, est) for key in ("hand", "c"))
    return dict(
        n=n, eligible=len(clean), issued=accepted, comparisons=contrasts, all_levels=2 + len(est["by"])
    )


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    assert __debug__ and not AUDIT.exists() and pin == sha(RESULT)
    info = read(RESULT)
    archive = OUT / "freeze.json"
    raw = read(archive)
    assert sha(archive) == info["freeze"]
    source = OUT.parent / "preparation.json"
    assert sha(source) == raw["inputs"]["preparation"]
    card = read(EXPORT / "reader.json")
    assert sha(EXPORT / "reader.json") == raw["inputs"]["model"]
    names = set(read(EXPORT / "names.json"))
    assert sha(EXPORT / "names.json") == card["files"]["names.json"]
    old = set(read(ROOT / "heritage/alphabet.json"))
    pages = list(load_rows(BASE / "records.jsonl.gz", read(source)["ledger"]))
    answers = list(load_rows(BASE / "readings.jsonl.gz", raw["answers"]))
    rows = list(load_rows(BASE / "grades.jsonl.gz", info["ledger"]))
    assert len(rows) == len(answers) == len(pages) == 7020
    figures = {}
    for group in ("bei", "tie"):
        ids = [i for i, m in enumerate(pages) if m["corpus"] == group]
        figures[group] = recount(
            group,
            [pages[i] for i in ids],
            [answers[i] for i in ids],
            [r for r in rows if r["cohort"] == group],
            info["sets"][group],
            names,
            old,
            card["threshold"],
        )
    assert info["transfer"] and not info["smaller_comparable"]
    write(
        AUDIT,
        dict(
            source=pin,
            code=sha(__file__),
            outputs=raw["answers"],
            replay=figures,
            resources=receipt(cg, start),
        ),
    )
    print(sha(AUDIT), figures)


if __name__ == "__main__":
    main(sys.argv[1])
