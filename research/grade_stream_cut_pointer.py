"""Score registered continuous-page selections using original physical masks, one vote per article."""

from __future__ import annotations
from io import BytesIO
from copy import copy
from time import perf_counter
from zipfile import ZipFile
import sys
import json

import numpy as np
from rapidfuzz.distance import Levenshtein
from research import emit_stream_cut_pointer as trial, grade_stream_paper_questions as old
from research import stream_letter_coverage as masks
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

data = trial.data
ROOT = trial.pages.OUT
SCRIPT = "research/grade_stream_cut_pointer.py"
REPORT = ROOT / "result.json"
ROWS = ROOT / "questions.jsonl.gz"
SEED = 125398
METHODS = (*old.METHODS, *trial.TREATMENTS)


def earlier(pin):
    if not pin or sha(old.REPORT) != pin:
        raise ValueError("Require the signed comparison on the identical articles")
    initial = read(old.REPORT)
    assert initial["freeze"] == trial.pages.MEASURED
    return list(load_rows(old.SCORES / "questions.jsonl.gz", initial["files"]["questions.jsonl.gz"]))


def measure(freeze, comparison):
    plans, questions, records = trial.authenticated(freeze)
    original = trial.pages.base.verify(trial.pages.MEASURED)
    past = earlier(comparison)
    assert sha(data.panel.KEY) == read(data.panel.REPORT)["references"]
    assert sha(data.PAGES / "geometry.zip") == read(data.DOC)["files"]["geometry.zip"]
    sources = data.panel.inputs(data.SOURCE)
    labels = read(data.panel.KEY)
    index = {s["id"]: s["geometry"] for s in read(data.DOC)["roster"]}
    assert len(records) == len(past) == 688
    rows = []
    with ZipFile(data.PAGES / "geometry.zip") as masks_zip:
        for j, (plan, layout) in enumerate(zip(plans, original, strict=True)):
            i = plan["id"]
            doc = sources[i]
            assert (i, plan["edition"]) == (layout["id"], layout["edition"])
            assert doc["index"] == labels[i]["index"] == i and doc["track"] == "new"
            tape = masks_zip.read(index[i])
            assert data.digest(tape) == index[i]
            with np.load(BytesIO(tape), allow_pickle=False) as a:
                ink = masks.Ink(a["position"], a["owner"], a["shape"], layout, len(doc["context"]))
            positions = plan["positions"]
            assert positions == sorted(set(positions)) and len(positions) == plan["retained"]
            assert all(
                not len(ink.lines[k]) and layout["layout"][k][0] is None
                for k in set(range(ink.n)) - set(positions)
            )
            view = copy(ink)
            view.lines = [ink.lines[k] for k in positions]
            view.members = [set() for _ in range(len(ink.total))]
            for k, points in enumerate(view.lines):
                for v in np.unique(view.marks[points]):
                    view.members[v].add(k)
            view.n = len(positions)
            for slot in (0, 1):
                obs = records[len(rows)]
                baseline = past[len(rows)]
                assert obs["photo"] == j and obs["slot"] == baseline["question"] == slot
                assert baseline == json.loads(json.dumps(old.one(layout, labels[i], doc, ink, slot)))
                gold = labels[i]["labels"][slot]
                desired = [ink.target(*z) for z in masks.candidates(doc["context"], gold)]
                query = questions[i]["questions"][slot]
                row = {k: v for k, v in baseline.items() if k != "methods"}
                row["old_possible"] = row["possible"]
                row["possible"] = any(view.possible(t) is not None for t in desired)
                row["strict"] = any(view.possible(t, True) is not None for t in desired)
                row.update(
                    index=len(rows),
                    source=plan["image"],
                    ordered=plan["ordered"],
                    terms=obs["length"],
                    characters=len(doc["context"]),
                    query=len(query),
                )
                row["methods"] = {
                    k: {c: v[c] for c in ("covered", "strict")} for k, v in baseline["methods"].items()
                }
                row["errors"] = {
                    k: [Levenshtein.distance(query, q), Levenshtein.distance(doc["context"], p)]
                    for k, (q, p) in obs["words"].items()
                }
                for key, reply in obs["arms"].items():
                    addr = obs["addresses"][key]
                    hit = exact = spelling = False
                    if reply is not None:
                        a, b = reply["left"], reply["right"]
                        assert 0 <= a < b <= len(positions) and b - a <= 96
                        assert addr == positions[a:b]
                        totals = ink.count(addr[0], addr[-1] + 1)
                        points = np.unique(np.concatenate([ink.lines[p] for p in addr]))
                        assert np.array_equal(
                            totals, np.bincount(ink.marks[points], minlength=len(ink.total))
                        )
                        hit = any(ink.mark(totals, target, False) for target in desired)
                        exact = any(ink.mark(totals, target, True) for target in desired)
                        spelling = obs["words"][key.split("-")[1]][1][a:b] in gold
                    else:
                        assert not addr and obs["views"][key]["missing"]
                    assert not exact or hit and row["strict"]
                    assert not hit or row["possible"]
                    row["methods"][key] = dict(
                        covered=hit,
                        strict=exact,
                        spelling=spelling,
                        returned=bool(reply),
                        surface=reply["surface"] if reply else None,
                    )
                rows.append(row)
            if j % 64 == 63:
                print("masks", j + 1, flush=True)
    return rows


def pairs():
    for arm in trial.ARMS:
        for method, control in [("cuts", "field"), ("anchors", "cuts")]:
            yield arm + "-" + method, arm + "-" + control
        for method in trial.MODES:
            for oldkey in ("dual", "reading"):
                yield arm + "-" + method, oldkey


def contrast(a, b):
    x = a.astype(int) - b.astype(int)
    assert x.ndim == 2
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = rng.integers(len(x), size=(10000, len(x)))
    lo, hi = np.percentile(x.sum(axis=1)[ids].sum(1) / x.size, [2.5, 97.5])
    return dict(
        diff=float(x.mean()),
        lower=float(lo),
        upper=float(hi),
        gain=int((x > 0).sum()),
        loss=int((x < 0).sum()),
    )


def metrics(rows, stride):
    assert len(rows) % stride == 0
    matrix = {
        k: np.asarray([r["methods"][k]["covered"] for r in rows]).reshape(-1, stride) for k in METHODS
    }
    assert all(
        len({r["family"] for r in rows[i : i + stride]}) == 1 for i in range(0, len(rows), stride)
    )
    assert len({r["family"] for r in rows}) == len(rows) // stride
    scores = {}
    for k, m in matrix.items():
        scores[k] = dict(
            covered=int(m.sum()),
            all=int(m.all(axis=1).sum()),
            strict=sum(r["methods"][k]["strict"] for r in rows),
        )
        if k in trial.TREATMENTS:
            scores[k].update(
                spelling=sum(r["methods"][k]["spelling"] for r in rows),
                returned=sum(r["methods"][k]["returned"] for r in rows),
            )
    lengths = [sum(r["query"] for r in rows), sum(r["characters"] for r in rows[::2])]
    mistakes = {
        k: [sum(r["errors"][k][i] for r in rows[:: i + 1]) for i in range(2)] for k in trial.MODES
    }
    return dict(
        n=len(rows),
        families=len(rows) // stride,
        possible=sum(r["possible"] for r in rows),
        strict_possible=sum(r["strict"] for r in rows),
        length=lengths,
        errors=mistakes,
        methods=scores,
        contrasts={k + "_vs_" + c: contrast(matrix[k], matrix[c]) for k, c in pairs()},
    )


def summarize(rows):
    results = {}
    for language in data.panel.LANGS:
        block = [r for r in rows if r["language"] == language]
        assert [r["edition"] for r in block] == [
            e for _ in range(len(block) // 4) for e in data.CONDITIONS for _ in range(2)
        ]
        results[language] = {
            "both": metrics(block, 4),
            **{e: metrics([r for r in block if r["edition"] == e], 2) for e in data.CONDITIONS},
        }
    decisions = {}
    for arm in trial.ARMS:
        signals = {
            key: all(v["both"]["contrasts"][arm + key]["lower"] > 0 for v in results.values())
            for key in ("-cuts_vs_" + arm + "-field", "-anchors_vs_" + arm + "-cuts")
        }
        cuts, anchored = signals.values()
        dual = all(
            v[e]["contrasts"][arm + "-cuts_vs_dual"]["diff"] >= 0
            for v in results.values()
            for e in data.CONDITIONS
        )
        decisions[arm] = dict(
            adaptation=cuts,
            anchoring=anchored,
            dual=dual,
            eligible_for_live=cuts and dual,
            eligible_anchor=cuts and dual and anchored,
        )
    return results, decisions


def main(freeze, comparison):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or REPORT.exists() or ROWS.exists():
        raise ValueError("Keep the original report")
    rows = measure(freeze, comparison)
    results, decisions = summarize(rows)
    assert len(rows) == 688
    assert sha(old.REPORT) == comparison and sha(trial.OUT) == freeze
    write(
        REPORT,
        dict(
            freeze=freeze,
            comparison=comparison,
            code={p: sha(p) for p in [SCRIPT, old.SCRIPT, "research/stream_letter_coverage.py"]},
            rows=save_rows(ROWS, rows),
            results=results,
            decision=decisions,
            runtime=receipt(cg, t),
        ),
    )
    print("terminal", sha(REPORT), decisions)


if __name__ == "__main__":
    main(*sys.argv[1:])
