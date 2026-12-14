"""Verify decisions and physical points by independent containment and paired resampling."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter
from contextlib import ExitStack
from io import BytesIO
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from research import check_stream_image_pointer as audit, check_stream_paper_answers as sweep
from research import grade_stream_cut_pointer as grade
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

trial = grade.trial
data = trial.data
OUT = grade.ROOT / "verification.json"
SCRIPT = "research/check_stream_cut_pointer.py"


def edits(a, b):
    if not a:
        return len(b)
    seen = {}
    for j, c in enumerate(a):
        seen[c] = seen.get(c, 0) | (1 << j)
    p = -1
    n = 0
    cost = len(a)
    end = 1 << (cost - 1)
    for c in b:
        m = seen.get(c, 0) | n
        z = (((m & p) + p) ^ p) | m
        h = n | ~(z | p)
        v = p & z
        cost += bool(h & end) - bool(v & end)
        h = 1 | (h << 1)
        p = (v << 1) | ~(h | z)
        n = h & z
    return cost


def wires(joint, store, names, key):
    names.add(key + ".eqg")
    packet = store.read(key + ".eqg")
    assert sweep.digest(packet) == key
    return audit.content(joint.read(trial.pages.loads(packet, joint)).cells)


def crosscheck(freeze, report, rows):
    plans, _, observations = trial.authenticated(freeze)
    _, joint = trial.pages.lexicon()
    sources = data.panel.inputs(data.SOURCE)
    refs = read(data.panel.KEY)
    links = {s["id"]: s["geometry"] for s in read(data.DOC)["roster"]}
    initial = trial.pages.base.verify(trial.pages.MEASURED)
    before = grade.earlier(report["comparison"])
    names = set()
    checks = Counter()
    discrepancy = 0.0
    with ExitStack() as stack:
        store = stack.enter_context(ZipFile(trial.LOCAL / "pictures.zip"))
        original = stack.enter_context(ZipFile(trial.pages.base.ROOT / "ink.zip"))
        geometry = stack.enter_context(ZipFile(data.PAGES / "geometry.zip"))
        files = {k: stack.enter_context((trial.LOCAL / k).open("rb")) for k in trial.TABLES}
        for j, (plan, old) in enumerate(zip(plans, initial, strict=True)):
            i = plan["id"]
            doc = sources[i]
            assert doc["index"] == old["id"] == i and old["image"] == plan["image"]
            geo = geometry.read(links[i])
            assert sweep.digest(geo) == links[i]
            pos = plan["positions"]
            field = audit.content(trial.pages.field(joint, original, plan))
            source = wires(joint, store, names, plan["ordered"])
            assert sweep.finger(source) == plan["fingerprint"] and source == tuple(field[k] for k in pos)
            assert pos == sorted(set(pos)) and all(
                box[0] is None or h in pos for h, box in enumerate(old["layout"])
            )
            with np.load(BytesIO(geo), allow_pickle=False) as t:
                raster = sweep.Sweep(
                    t["position"],
                    t["owner"],
                    t["shape"],
                    [old["layout"][h] for h in pos],
                    len(doc["context"]),
                    old["angle"],
                    old["deskew"],
                )
            checks["original"] += len(field)
            checks["retained"] += len(source)
            for slot in (0, 1):
                m = j * 2 + slot
                r = rows[m]
                obs = observations[m]
                assert (r["index"], r["id"], r["question"], r["family"], r["edition"]) == (
                    m,
                    i,
                    slot,
                    doc["family"],
                    old["edition"],
                )
                assert r["language"] == doc["language"] and r["source"] == plan["image"]
                q = wires(joint, store, names, obs["question"])
                query = doc["questions"][slot]
                assert q == audit.content(joint.alphabet.spelling.render(query.encode()))
                assert (
                    len(q) == obs["query"] == r["query"] and len(source) == r["terms"] == obs["length"]
                )
                assert r["characters"] == len(doc["context"])
                assert obs["ordered"] == r["ordered"] == plan["ordered"]
                gold = refs[i]["labels"][slot]
                occurrences = sweep.ranges(doc["context"], gold)
                assert r["occurrences"] == len(occurrences)
                tol = raster.intervals(occurrences)
                strict = raster.intervals(occurrences, True)
                assert raster.possible(tol) == r["possible"] and raster.possible(strict) == r["strict"]
                assert r["old_possible"] == before[m]["possible"]
                for name in grade.old.METHODS:
                    assert all(
                        r["methods"][name][f] == before[m]["methods"][name][f]
                        for f in ("covered", "strict")
                    )
                for k, (w, p) in obs["words"].items():
                    assert r["errors"][k] == [edits(query, w), edits(doc["context"], p)]
                for k in trial.TREATMENTS:
                    z = obs["views"][k]
                    w = 160 if k.startswith("native") else 448
                    audit.checked(files[k + ".u8"], (len(source) + len(q)) * w, z["heads"])
                    raw = audit.checked(files[k + ".logits"], len(source) * 384, obs["scores"][k])
                    span, best, next_, terms, ties = audit.replay(raw, len(source))
                    checks["laws"] += 1
                    checks["ties"] += int(ties > 1)
                    checks["intervals"] += terms
                    candidate = obs["arms"][k]
                    measured = r["methods"][k]
                    assert bool(candidate) == measured["returned"] and bool(candidate) != z["missing"]
                    if candidate is None:
                        assert not obs["addresses"][k] and not any(measured.values())
                        checks["missing"] += 1
                        continue
                    discrepancy = max(
                        discrepancy,
                        abs(candidate["probability"] - best),
                        abs(candidate["runner_up"] - next_),
                    )
                    a, b = sweep.parse(b64decode(candidate["code"], validate=True))
                    assert span == (a, b) == (candidate["left"], candidate["right"])
                    assert obs["addresses"][k] == pos[a:b]
                    assert measured["surface"] == candidate["surface"]
                    reply = wires(joint, store, names, candidate["surface"])
                    assert reply == source[a:b] and sweep.finger(reply) == candidate["sha256"]
                    assert measured["covered"] == raster.covers(span, tol)
                    assert measured["strict"] == raster.covers(span, strict)
                    assert measured["spelling"] == (obs["words"][k.split("-")[1]][1][a:b] in gold)
                    checks["selected"] += len(reply)
            if j % 64 == 63:
                print("page", j + 1, checks["laws"], flush=True)
        assert (
            all(not f.read(1) for f in files.values())
            and names == set(store.namelist())
            and len(names) == read(trial.OUT)["distinct"]
        )
    assert checks["laws"] == 4128 and discrepancy < 5e-5
    return dict(checks, max_probability_error=discrepancy)


def stats(rows, result):
    checks = Counter()
    for language, blocks in result["results"].items():
        for edition, table in blocks.items():
            section = [
                r
                for r in rows
                if r["language"] == language and (edition == "both" or r["edition"] == edition)
            ]
            assert table["n"] == len(section)
            assert sum(x["possible"] for x in section) == table["possible"]
            assert sum(x["strict"] for x in section) == table["strict_possible"]
            assert table["length"] == [
                sum(x["query"] for x in section),
                sum(x["characters"] for x in section if x["question"] == 0),
            ]
            for k in trial.MODES:
                assert table["errors"][k] == [
                    sum(x["errors"][k][0] for x in section),
                    sum(x["errors"][k][1] for x in section if x["question"] == 0),
                ]
            families = list(dict.fromkeys(r["family"] for r in section))
            assert table["families"] == len(families)
            for k, totals in table["methods"].items():
                for metric, count in totals.items():
                    if metric == "all":
                        assert count == sum(
                            all(r["methods"][k]["covered"] for r in section if r["family"] == f)
                            for f in families
                        )
                    else:
                        assert count == sum(r["methods"][k][metric] for r in section)
                    checks["totals"] += 1
            for pair, report in table["contrasts"].items():
                a, b = pair.split("_vs_")
                changes = Counter()
                before = after = 0
                for row in section:
                    step = int(row["methods"][a]["covered"]) - int(row["methods"][b]["covered"])
                    changes[row["family"]] += step
                    after += step > 0
                    before += step < 0
                d = np.array([changes[k] for k in families])
                sampled = np.random.default_rng(125398).choice(d, (10000, len(d)))
                lo, hi = np.quantile(sampled.sum(1) / len(section), [0.025, 0.975])
                assert report == dict(
                    gain=after, loss=before, diff=float(d.sum() / len(section)), lower=lo, upper=hi
                )
                checks["limits"] += 1
    for k, z in result["decision"].items():
        cuts = anchors = ties = True
        for units in result["results"].values():
            delta = units["both"]["contrasts"]
            cuts &= delta[k + "-cuts_vs_" + k + "-field"]["lower"] > 0
            anchors &= delta[k + "-anchors_vs_" + k + "-cuts"]["lower"] > 0
            for e in ("clean", "noisy"):
                methods = units[e]["methods"]
                ties &= methods[k + "-cuts"]["covered"] >= methods["dual"]["covered"]
        assert z == dict(
            adaptation=cuts,
            anchoring=anchors,
            dual=ties,
            eligible_for_live=cuts and ties,
            eligible_anchor=cuts and ties and anchors,
        )
    return checks


def main(freeze, pin):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or not pin or sha(grade.REPORT) != pin or OUT.exists():
        raise ValueError("Supply original grade digest")
    report = read(grade.REPORT)
    assert freeze == report["freeze"] and all(sha(k) == v for k, v in report["code"].items())
    rows = list(load_rows(grade.ROWS, report["rows"]))
    assert len(rows) == 688
    counts = crosscheck(freeze, report, rows)
    totals = stats(rows, report)
    assert totals["limits"] == 96
    write(
        OUT,
        dict(
            script=sha(SCRIPT),
            report=pin,
            freeze=freeze,
            checks=counts,
            quantities=totals,
            decision=report["decision"],
            runtime=receipt(cg, t),
        ),
    )
    print("terminal", sha(OUT), counts, totals, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
