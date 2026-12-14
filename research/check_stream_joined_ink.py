"""Independent replay of optical routing, answer pixels, sample pairing and intervals."""

from __future__ import annotations
import sys
from time import perf_counter
from collections import Counter, defaultdict
from hashlib import sha256
import math
from zipfile import ZipFile
import numpy as np
from research import grade_stream_joined_ink as paired, check_stream_hands as earlier
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from radial import stream_pointer_vision as sight
from radial.stream_reading_pixels import coarse, glyph_views

trial = paired.trial
OUT = trial.HERE / "verification.json"
SCRIPT = "research/check_stream_joined_ink.py"
approx = earlier.approx


def take(f, dtype, n, pin):
    raw = f.read(n * np.dtype(dtype).itemsize)
    assert sha256(raw).hexdigest() == pin
    return np.frombuffer(raw, dtype, count=n)


def routes(meta, rows, fetch, alphabet, arm):
    """Recover physical IDs, style observations, and both multiplier traces."""
    stats = Counter()
    summary = defaultdict(lambda: defaultdict(list))
    with (trial.ROOT / arm / "gates.bin").open("rb") as f:
        batch = trial.run.BATCH
        for start, z in zip(range(0, len(rows), batch), meta["batches"], strict=True):
            pack = rows[start : start + batch]
            context = take(f, sight.INDEX, z["n"], z["reading"])
            index = take(f, "<i4", z["n"], z["index"])
            values = take(f, "<f4", 2 * z["n"], z["gates"]).reshape(-1, 2)
            seen = {}
            order = []
            images = sha256()
            for rec in pack:
                for stream in fetch(rec):
                    for cell in stream.cells:
                        key = cell.width, cell.height, cell.rgba
                        if key not in seen:
                            seen[key] = len(seen) + 1
                            full, tight = glyph_views(cell)
                            images.update(coarse(full[None]))
                            images.update(tight)
                        order.append(seen[key])
            assert (
                len(seen) == z["tiles"]
                and np.array_equal(index, order)
                and images.hexdigest() == z["sensor"]
            )
            assert (
                np.isfinite(values).all()
                and (values[:, 0] >= 0).all()
                and (values[:, 0] <= 2).all()
                and (np.abs(values[:, 1]) <= 1).all()
            )
            if arm.startswith("suppress-"):
                assert not np.count_nonzero(values[:, 1])
            offset = 0
            for row in pack:
                for k, col in enumerate(("printed", "stroke")):
                    summary[row["edition"]][col].append(values[offset : offset + row["cells"], k])
                offset += row["cells"]
            assert offset == z["n"]
            assert (context["confidence"] >= context["second"]).all() and (
                context["confidence"] <= 1
            ).all()
            assert (context["second"] >= 0).all()
            answer = context["value"]
            stats["positions"] += len(answer)
            joined = "".join(alphabet[k] for k in answer)
            assert joined == "".join("".join(row["words"]) for row in pack)
        assert not f.read(1)
    gates = {}
    for view in trial.VIEWS:
        gates[view] = {}
        for name, arrays in summary[view].items():
            a = np.concatenate(arrays).astype(np.float64)
            gates[view][name] = dict(
                count=len(a),
                mean=float(a.mean()),
                nonzero=int(np.count_nonzero(a)),
                negative=int(np.count_nonzero(a < 0)),
                percentiles=np.percentile(a, [0, 10, 50, 90, 100]).tolist(),
            )
    return dict(stats, gates=gates)


def recount(pin, r):
    seal, paths = trial.checked(pin)
    assert r["ledger"] == sha(paired.LEDGER)
    assert r["previous"] == paired.BASE == sha(paired.old.OUT)
    previous = read(paired.old.OUT)
    old = load_rows(paired.old.LEDGER, previous["ledger"])
    rows = list(load_rows(paired.LEDGER, r["ledger"]))
    src = trial.data
    materials = src.cases.panel.inputs(src.cases.data.SOURCES)
    assert sha(src.cases.panel.KEY) == read(src.cases.panel.REPORT)["references"]
    gold = read(src.cases.panel.KEY)
    count = Counter()
    _, joint = src.lexicon()
    with ZipFile(src.LOCAL / "pages.zip") as images:
        fetch = trial.pages(images, joint)
        alphabet = trial.ink.old.source.alphabet()
        report = {k: routes(seal["release"][k], paths[k], fetch, alphabet, k) for k in trial.VARIANTS}
        for j, (record, earlier_row, row) in enumerate(
            zip(src.inputs(seal["bindings"]["sources"]), old, rows, strict=True)
        ):
            for k in ("lang", "index", "doc", "slot"):
                assert record[k] == row[k] == earlier_row[k]
            doc, slot = row["doc"], row["slot"]
            labels = gold[doc]["labels"][slot]
            question = materials[doc]["questions"][slot]
            actual = materials[doc]["context"]
            marks = set(record["edits"])
            for pos, view in enumerate(trial.VIEWS):
                result = row["editions"][view]
                assert set(result) == set(paired.EYES)
                for mode in paired.old.EYES:
                    assert result[mode] == earlier_row["editions"][view][mode]
                for arm in trial.VARIANTS:
                    x = result["fusion-" + arm if arm in trial.ARMS else arm]
                    seen = paths[arm][3 * j + pos]
                    assert seen["edition"] == view and seen["initial"] == row["index"]
                    q, p = fetch(seen)
                    assert len(q) == len(question) and len(p) == len(actual)
                    first, second = seen["words"]
                    earlier.check_reading(question, first, marks, x["question"])
                    earlier.check_reading(actual, second, marks, x["passage"])
                    pixels = earlier.view(p)
                    count["positions"] += len(q) + len(p)
                    for a in paired.arms(arm):
                        earlier.check_answer(
                            seen["arms"][a],
                            x["answers"][a],
                            paths[arm][3 * j]["arms"][a],
                            labels,
                            marks,
                            actual,
                            second,
                            pixels,
                            pos == 0,
                        )
                        count["answers"] += 1
    assert len(rows) == 344 and count["answers"] == 344 * 24
    assert count["positions"] == sum(v["positions"] for v in report.values())
    return seal, rows, dict(count), report


def verify_block(block, label, stats, method):
    n = len(block) // 2
    assert len({x["doc"] for x in block}) == n
    arrays = {}
    for m, row in stats["readers"].items():
        units = [x["editions"][label][m] for x in block]
        records = arrays[m] = {}
        for h in ["edited", "unaffected"]:
            good, total = (
                [sum(x[field][h][k] for field in ("question", "passage")) for x in units]
                for k in ["correct", "all"]
            )
            val = row[h]
            assert val["correct"] == sum(good) and val["all"] == sum(total)
            assert val["empty"] == total.count(0) and val["with_positions"] + val["empty"] == 2 * n
            assert val["complete"] == sum(c == d and d > 0 for c, d in zip(good, total, strict=True))
            records[h] = [
                sum(good[i : i + 2]) / sum(total[i : i + 2])
                for i in range(0, 2 * n, 2)
                if sum(total[i : i + 2])
            ]
            assert len(records[h]) == val["articles"]
            approx(math.fsum(records[h]) / len(records[h]), val["macro"])
        for arm, row2 in row["answers"].items():
            hits = [x["answers"][arm] for x in units if x["answers"][arm]["exact"]]
            per = [int(x["answers"][arm]["exact"]) for x in units]
            records[arm] = [sum(per[j : j + 2]) / 2 for j in range(0, len(per), 2)]
            records[arm + "_both"] = [int(z == 1) for z in records[arm]]
            assert row2 == dict(
                exact=len(hits),
                both=sum(records[arm + "_both"]),
                with_mark=sum(x["uses_mark"] for x in hits),
                despite_misreading=sum(x["mistaken_mark"] for x in hits),
            )
    intervals = 0
    for control, gains in stats["gains"][method].items():
        assert set(gains) == set(arrays[control]).intersection(arrays[method])
        for key, r in gains.items():
            differences = np.subtract(arrays[method][key], arrays[control][key])
            n = int(r["n"])
            assert differences.shape == (n,)
            draws = np.random.default_rng(125412).choice(differences, (10000, n))
            ci = np.quantile(draws.sum(1) / n, [0.025, 0.975])
            for a, b in zip(
                [math.fsum(differences) / n, *ci], [r["mean"], r["lower"], r["upper"]], strict=True
            ):
                approx(a, b)
            intervals += 1
    return intervals


def main(pin):
    start = perf_counter()
    state = cpu()
    if not __debug__ or not pin or sha(paired.OUT) != pin or OUT.exists():
        raise ValueError("Require signed outcome and fresh verification path")
    scores = read(paired.OUT)
    assert scores["seed"] == 125412 and sha(paired.SCRIPT) == scores["script"]
    seal, rows, count, details = recount(scores["freeze"], scores)
    values = {}
    ci = 0
    for lang in ("en", "zh"):
        block = [x for x in rows if x["lang"] == lang]
        for view in trial.VIEWS:
            stats = scores["results"][lang][view]
            assert set(stats["readers"]) == set(paired.EYES)
            for arm in paired.NEW:
                ci += verify_block(block, view, stats, arm)
                for other, record in stats["transitions"][arm].items():

                    def result(row, reader):
                        return row["editions"][view][reader]["answers"]["native"]["exact"]

                    diffs = [result(row, arm) - result(row, other) for row in block]
                    assert record == dict(up=diffs.count(1), down=diffs.count(-1))
            for key in paired.EYES:
                values[lang, view, key] = sum(
                    r["editions"][view][key]["answers"]["native"]["exact"] for r in block
                )
    viable = []
    for method in ("fusion-field", "fusion-dense"):

        def total(k):
            return sum(values[lang, "matched", k] for lang in ("en", "zh"))

        gain = total(method) - max(total("ink-dense"), total("hands"))
        a = values["en", "matched", method] - values["en", "matched", "hands"]
        b = values["zh", "matched", method] - values["zh", "matched", "ink-dense"]
        minimum = min(
            (values[k, "mixed", method] - values[k, "mixed", "hands"]) / n
            for k, n in [("en", 192), ("zh", 152)]
        )
        ok = gain >= 6 and a >= -4 and b >= -2 and minimum >= -0.02
        rec = scores["decision"]["by_encoder"][method]
        assert ok == rec["eligible"] and rec["total"] == total(method)
        m, n = [
            scores["results"][k]["matched"]["gains"][method]["hands"]["native"]["lower"]
            for k in ("en", "zh")
        ]
        assert rec["test"] == (m > -0.03 and n > 0)
        if ok:
            viable.append(method)
    if len(viable) == 2 and any(
        values[k, "matched", "fusion-dense"] - values[k, "matched", "fusion-field"] > 2
        for k in ("en", "zh")
    ):
        viable.remove("fusion-field")
    assert scores["decision"]["option"] == (viable[0] if viable else None)
    write(
        OUT,
        dict(
            script=sha(SCRIPT),
            source=pin,
            freeze=scores["freeze"],
            physical=count,
            coefficients=details,
            intervals=ci,
            decision=scores["decision"],
            cost=receipt(state, start),
        ),
    )
    print("verified", count, ci, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
