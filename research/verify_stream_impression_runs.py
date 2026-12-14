"""Independent automaton, interval grades and live image path."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import subprocess
import math
import sys
import json
import numpy as np
from radial import stream_impression as model
from radial.stream_ink_sheet import unpack, sheet
from research import grade_stream_impression_runs as grade
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

emit = grade.emit
src = emit.src
data = src.data
OUT = src.PUBLIC / "verification.json"
CLI = "radial/quote_impression.py"
SCRIPT = "research/verify_stream_impression_runs.py"


def hit(pattern, dists):
    """State k is the longest suffix equal to the first k keys of pattern."""
    n = len(pattern)
    transitions = {}
    for k in range(n):
        for token in set(pattern):
            trial = pattern[:k] + (token,)
            transitions[k, token] = max(
                j for j in range(k + 2) if trial[len(trial) - j :] == pattern[:j]
            )
    current = {0: 1.0}
    success = 0.0
    for site in dists:
        after = {}
        for k, m in current.items():
            for tok, p in site.items():
                if not p:
                    continue
                step = transitions.get((k, tok), 0)
                if step == n:
                    success += m * p
                else:
                    after[step] = after.get(step, 0.0) + m * p
        current = after
    assert abs(1.0 - math.fsum(current.values()) - success) < 1e-10
    return success


def check(q, x, y, p):
    q, x, y = tuple(q), tuple(x), tuple(y)
    dists = [{a: 1.0} if a == b else {a: 1.0 - c, b: c} for a, b, c in zip(x, y, p, strict=True)]
    got, _ = model.expected(q, x, y, p)
    expect = np.zeros_like(got)
    for k, n in enumerate((1, 2, 4, 8, 16)):
        if n > min(len(q), len(x)):
            continue
        unique = {}
        for i in range(len(q) - n + 1):
            r = q[i : i + n]
            if r not in unique:
                unique[r] = hit(r, dists)
            expect[i, k * 2] = expect[i + n - 1, k * 2 + 1] = unique[r]
        for j in range(len(x) - n + 1):
            mass = 0.0
            for pattern in unique:
                prod = 1.0
                for h, t in enumerate(pattern):
                    prod *= dists[j + h].get(t, 0.0)
                    if not prod:
                        break
                mass += prod
            expect[len(q) + j, k * 2] = expect[len(q) + j + n - 1, k * 2 + 1] = mass
    difference = float(np.abs(expect - got).max())
    assert difference < 1e-10
    return dict(n=got.size, error=difference)


def masks(outputs, rows):
    docs = data.panel.inputs(data.SOURCE)
    answers = read(data.panel.KEY)
    index = {s["id"]: s["geometry"] for s in read(data.DOC)["roster"]}
    n = 0
    with ZipFile(data.PAGES / "geometry.zip") as z:
        for j, (plan, layout, queries) in enumerate(src.roster()):
            i = plan["id"]
            context = docs[i]["context"]
            buf = z.read(index[i])
            assert sha256(buf).hexdigest() == index[i]
            with np.load(BytesIO(buf), allow_pickle=False) as item:
                x, y, w, h = grade.masks.transform(
                    item["position"], item["shape"], layout["angle"], layout["deskew"]
                )
                labels = item["owner"].astype("i8")
                total = np.bincount(labels, minlength=len(context))
            assert list(layout["plane"]) == [w, h]
            for slot in (0, 1):
                row = rows[2 * j + slot]
                desired = []
                for left, right in grade.masks.candidates(context, answers[i]["labels"][slot]):
                    need = np.zeros(len(context), bool)
                    need[left:right] = True
                    desired.append(need)
                for key, answer in outputs[2 * j + slot]["answers"].items():
                    keep = np.zeros(len(labels), bool)
                    for u in plan["positions"][answer["start"] : answer["stop"]]:
                        rect = layout["layout"][u][0]
                        if rect:
                            a, b, c, d = rect
                            keep |= (x >= a) & (x < c) & (y >= b) & (y < d)
                    captured = np.bincount(labels[keep], minlength=len(context))
                    errors = [abs(captured - total * t) for t in desired]
                    assert row["responses"][key]["strict"] == any(not delta.any() for delta in errors)
                    assert row["responses"][key]["covered"] == any(
                        (10 * delta <= total).all() for delta in errors
                    )
                    n += 1
    assert n == 4128
    return n


def verify_draws(rows, result):
    count = 0
    for lang, table in result["results"].items():
        for name, stats in table.items():
            lines = [
                r for r in rows if r["language"] == lang and (name == "both" or r["edition"] == name)
            ]
            stride = 4 if name == "both" else 2
            assert stats["n"] == len(lines)
            rng = np.random.Generator(np.random.PCG64(821460))
            picks = rng.integers(0, len(lines) // stride, size=10000 * (len(lines) // stride)).reshape(
                10000, -1
            )
            for key, t in stats["methods"].items():
                v = np.array([r["responses"][key]["covered"] for r in lines], int)
                w = np.array([r["responses"]["marginal"]["covered"] for r in lines], int)
                assert sum(v) == t["hits"] and sum(v[::2] * v[1::2]) == t["both"]
                assert sum(r["responses"][key]["strict"] for r in lines) == t["strict"]
                assert (v.reshape(-1, stride).sum(1) == stride).sum() == t["all"]
                delta = (w - v).reshape(-1, stride).sum(1)[picks].sum(1) / len(lines)
                c = t["vs_marginal"]
                assert np.max(abs(np.quantile(delta, [0.025, 0.975]) - [c["lower"], c["upper"]])) < 1e-14
                assert c["marginal_gain"] == sum(w > v) and c["marginal_loss"] == sum(w < v)
                count += 1
    return count


def cli(targets, outputs, fit):
    # Supply the question as an anonymous portable picture instead of passing
    # licensed wording through command-line arguments.
    cmds = []
    with ZipFile(data.PAGES / "images.zip") as z:
        deck = {j: item for j, item in enumerate(src.roster()) if j in targets}
        font = src.app.Shaper()
        for j, (plan, _, queries) in deck.items():
            q = font(queries[0]).cells.strip_labels()
            blob = z.read(plan["image"])
            assert sha256(blob).hexdigest() == plan["image"]
            with TemporaryDirectory(dir=src.PRIVATE) as temp:
                d = Path(temp)
                (d / "q.html").write_bytes(sheet(q))
                (d / "page").write_bytes(blob)
                path = d / "response"
                t = perf_counter()
                result = subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "radial.quote_impression",
                        str(d / "page"),
                        "--question-sheet",
                        str(d / "q.html"),
                        "--fit",
                        fit,
                        "--output",
                        str(path),
                        "--packet",
                    ]
                )
                total = perf_counter() - t
                reply = read(path / "answer.json")
                assert json.loads(result)["pixels"] == reply["pixels"]
                assert reply["query"] == q.fingerprint and reply["image"] == plan["image"]
                for fn, digest in reply["files"].items():
                    assert sha(path / fn) == digest
                with (path / "answer.html").open("rb") as f:
                    assert unpack(f.read()).fingerprint == reply["pixels"]
                test = outputs[2 * j]
                calc = test["answers"]["marginal"]
                cmds.append(
                    dict(
                        ink=reply["source"] == plan["fingerprint"],
                        print=reply["printed"] == test["source"]["reprint"],
                        span=(reply["start"], reply["stop"]) == (calc["start"], calc["stop"]),
                        output=reply["pixels"] == calc["pixels"],
                        exact_probability=reply["probability"] == calc["probability"],
                        seconds=total,
                        peak_kib=reply["peak_kib"],
                        stages=reply["clock"],
                        resources=reply["observations"],
                    )
                )
    assert len(cmds) == 4
    return cmds


def main(pin):
    t = perf_counter()
    cg = cpu()
    if OUT.exists() or not pin or sha(grade.OUT) != pin:
        raise ValueError("Require the complete study")
    report = read(grade.OUT)
    archive, outputs = emit.verify(report["freeze"])
    rows = list(load_rows(grade.LEDGER, report["ledger"]))
    intervals = verify_draws(rows, report)
    votes = masks(outputs, rows)
    first = {}
    for r in rows:
        first.setdefault((r["language"], r["edition"]), r["index"] // 2)
    keys = set(first.values())
    results = []
    for row, q, p in src.cases(src.app.Shaper()):
        if row["photo"] not in keys:
            continue
        results.append(check(*([g.digest for g in f.cells] for f in (q, p.source, p.reprint)), p.chance))
    assert len(results) == 8
    live = cli(keys, outputs, archive["bindings"]["fit"])
    assert sha(grade.OUT) == pin and sha(emit.OUT) == report["freeze"]
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            grades=pin,
            code={
                p: sha(p) for p in (SCRIPT, CLI, grade.SCRIPT, emit.SCRIPT, "radial/quote_glance_cpu.py")
            },
            votes=votes,
            intervals=intervals,
            commands=live,
            physical_matches={
                k: sum(r[k] for r in live)
                for k in ("ink", "print", "span", "output", "exact_probability")
            },
            automaton_inputs=len(results),
            automaton_features=sum(r["n"] for r in results),
            max_drift=max(r["error"] for r in results),
            cost=cost,
        ),
    )
    print(sha(OUT), read(OUT)["physical_matches"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
