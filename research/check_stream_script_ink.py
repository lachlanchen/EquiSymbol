"""Independent replay of optical routing, answer pixels, sample pairing and intervals."""

from __future__ import annotations
import sys
from time import perf_counter
from collections import Counter, defaultdict
from hashlib import sha256
import math
from zipfile import ZipFile
import numpy as np
from research import grade_stream_script_ink as paired, check_stream_hands as earlier
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from radial import stream_pointer_vision as sight
from radial.stream_reading_pixels import coarse, glyph_views
from radial.stream_script_vote import DETAIL

trial = paired.trial
OUT = trial.HERE / "verification.json"
SCRIPT = "research/check_stream_script_ink.py"
approx = earlier.approx


def take(f, dtype, n, pin):
    raw = f.read(n * np.dtype(dtype).itemsize)
    assert sha256(raw).hexdigest() == pin
    return np.frombuffer(raw, dtype, count=n)


def routes(meta, rows, fetch, alphabet, arm):
    """Reconstruct first-seen raster IDs, addresses and context-to-sensor substitutions."""
    stats = Counter()
    with (trial.ROOT / arm / "votes.bin").open("rb") as f:
        batch = trial.run.BATCH
        for start, z in zip(range(0, len(rows), batch), meta["batches"], strict=True):
            pack = rows[start : start + batch]
            context = take(f, sight.INDEX, z["n"], z["context"])
            index = take(f, "<i4", z["n"], z["index"])
            votes = take(f, DETAIL, z["tiles"], z["votes"])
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
            assert np.allclose(votes["origins"].sum(axis=1), 1, atol=1e-6)
            assert (votes["origins"] >= 0).all() and (votes["confidence"] <= 1).all()
            assert (votes["second"] >= 0).all() and (votes["second"] <= votes["confidence"]).all()
            choose = (votes["origins"][:, 1] + votes["origins"][:, 2] >= np.float32(0.95)) & (
                votes["confidence"] >= 0.5
            )
            assert np.array_equal(choose, votes["replace"])
            local = votes[index - 1]
            use = choose[index - 1]
            answer = np.where(use, local["name"], context["value"])
            stats["positions"] += len(answer)
            stats["adopted"] += int(use.sum())
            stats["changed"] += int((context["value"] != answer).sum())
            joined = "".join(alphabet[k] for k in answer)
            assert joined == "".join("".join(row["words"]) for row in pack)
        assert not f.read(1)
    return dict(stats)


def recount(pin, r):
    seal, paths = trial.checked(pin)
    assert r["ledger"] == sha(paired.LEDGER)
    assert r["previous"] == paired.BASE == sha(paired.previous.OUT)
    previous = read(paired.previous.OUT)
    old = load_rows(paired.previous.LEDGER, previous["ledger"])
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
        report = {k: routes(seal["release"][k], paths[k], fetch, alphabet, k) for k in trial.ARMS}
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
                for mode in paired.previous.EYES:
                    assert result[mode] == earlier_row["editions"][view][mode]
                for arm in trial.ARMS:
                    x = result["ink-" + arm]
                    seen = paths[arm][3 * j + pos]
                    assert seen["edition"] == view and seen["initial"] == row["index"]
                    q, p = fetch(seen)
                    assert len(q) == len(question) and len(p) == len(actual)
                    first, second = seen["words"]
                    earlier.check_reading(question, first, marks, x["question"])
                    earlier.check_reading(actual, second, marks, x["passage"])
                    pixels = earlier.view(p)
                    count["positions"] += len(q) + len(p)
                    for a in paired.previous.ARMS:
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
    assert len(rows) == 344 and count["answers"] == 344 * 18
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
        assert set(gains) == set(arrays[control]) == set(arrays[method])
        for key, r in gains.items():
            differences = np.subtract(arrays[method][key], arrays[control][key])
            n = int(r["n"])
            assert differences.shape == (n,)
            draws = np.random.default_rng(125399).choice(differences, (10000, n))
            ci = np.quantile(draws.sum(1) / n, [0.025, 0.975])
            for a, b in zip(
                [math.fsum(differences) / n, *ci], [r["mean"], r["lower"], r["upper"]], strict=True
            ):
                approx(a, b)
            intervals += 1
    return intervals


def isolated(pin, summaries):
    raw = trial.ink
    ready = raw.check(pin)
    base = raw.old
    alphabet = {c: i for i, c in enumerate(base.source.alphabet())}
    counts = defaultdict(Counter)
    per = defaultdict(Counter)
    each = defaultdict(Counter)
    digest = sha256()
    n = 0
    previous = load_rows(base.OUTPUT, read(base.OUT)["ledger"])
    current = load_rows(raw.OUTPUT, ready["ledger"])
    for one, two, (name, i, c, picture) in zip(previous, current, base.samples(True), strict=True):
        a, b, sensor = base.source.signature(picture)
        digest.update(sensor)
        for record in (one, two):
            assert record["source"] == name and record["ordinal"] == i
            assert record["raw"] == a.hex() and record["camera"] == b.hex()
        true = alphabet.get(c, -1)
        matches = {k: v[0] == true for k, v in one["readings"].items()}
        accepted = {}
        for k, v in two["readings"].items():
            pos, p, _, u, h = v
            mode = "ink-" + k
            matches[mode] = pos == true
            accepted[mode] = p >= 0.5 and np.float32(u + h) >= np.float32(0.95)
        assert set(matches) == set(paired.EYES)
        for group in [name] if name == "EMNIST" else [name, "history"]:
            totals = counts[group]
            totals["all"] += 1
            totals["known"] += int(true >= 0)
            per[group][c] += 1
            for m, right in matches.items():
                totals[m] += right
                if right:
                    each[group, m][c] += 1
                if m in accepted:
                    totals[m, "accepted"] += int(accepted[m])
                    totals[m, "good"] += int(right and accepted[m])
                    for alt, win in matches.items():
                        if win != right:
                            totals[m, alt, "gain" if right else "loss"] += 1
        n += 1
    assert n == 130024 and digest.hexdigest() == ready["pixels_sha256"]
    assert set(counts) == set(summaries)
    for group, result in summaries.items():
        computed = counts[group]
        assert len(per[group]) == result["labels"]
        assert result["all"] == computed["all"] and result["known"] == computed["known"]
        for m, t in result["readers"].items():
            assert t["correct"] == computed[m]
            approx(t["accuracy"], computed[m] / computed["all"])
            values = [each[group, m][letter] / total for letter, total in per[group].items()]
            approx(t["balanced_accuracy"], math.fsum(values) / len(values))
            if m in paired.NEW:
                assert t["accepted"] == computed[m, "accepted"]
                assert t["correct_accepted"] == computed[m, "good"]
                for alt, claims in t["changes"].items():
                    assert all(claims[u] == computed[m, alt, u] for u in ("gain", "loss"))
    return n


def decisions(r):
    d = r["decision"]
    tables = r["results"]
    candidates = []
    arms = paired.NEW
    hist = [r["isolated"][k]["readers"] for k in ("EMNIST", "history")]
    for new in arms:
        conditions = dict(
            isolated=all(s[new]["correct"] > s["hands"]["correct"] for s in hist),
            positions=True,
            mixed=True,
            retention=True,
        )
        success = True
        for result in tables.values():
            success &= result["matched"]["gains"][new]["print"]["native"]["lower"] > 0
            for control in ("field", "print"):
                conditions["positions"] &= (
                    result["matched"]["gains"][new][control]["edited"]["lower"] > 0
                )
                a, b = [result["mixed"]["readers"][t] for t in (new, control)]
                diff = sum(a[k]["correct"] - b[k]["correct"] for k in ("edited", "unaffected"))
                conditions["mixed"] &= -100 * diff <= a["edited"]["all"] + a["unaffected"]["all"]
                for v in ("mixed", "matched"):
                    p = result[v]["readers"]
                    gain = (
                        p[new]["answers"]["native"]["exact"] - p[control]["answers"]["native"]["exact"]
                    )
                    n = result[v]["gains"][new][control]["native"]["n"] * 2
                    conditions["retention"] &= -100 * gain <= 2 * n
        assert d["readers"][new] == dict(**conditions, answer=success, eligible=all(conditions.values()))
        if all(conditions.values()):
            candidates.append(new)
    a, b = [r["parameters"][arm]["total"] for arm in trial.ARMS]
    approx(d["parameter_factor"], a / b)
    efficient = (
        a >= 2 * b
        and d["readers"][arms[1]]["isolated"]
        and all(s[arms[0]]["accuracy"] - s[arms[1]]["accuracy"] <= 0.02 + 1e-14 for s in hist)
    )
    assert d["economical"] == efficient
    assert d["option"] == (candidates[-1 if efficient else 0] if candidates else None)


def main(pin):
    clock = perf_counter()
    unit = cpu()
    if not __debug__ or sha(paired.OUT) != pin or OUT.exists():
        raise ValueError("Check the registered first evaluation")
    result = read(paired.OUT)
    assert result["script"] == sha(paired.SCRIPT) and result["seed"] == 125399
    release, rows, counts, route = recount(result["freeze"], result)
    print("examined", counts, route, flush=True)
    tested = isolated(release["bindings"]["isolated"], result["isolated"])
    intervals = 0
    for lang, groups in result["results"].items():
        items = [r for r in rows if r["lang"] == lang]
        for name, stats in groups.items():
            for arm in paired.NEW:
                intervals += verify_block(items, name, stats, arm)
    assert intervals == 2 * 3 * 2 * 4 * 8
    decisions(result)
    assert sha(paired.OUT) == pin
    summary = dict(
        script=sha(SCRIPT),
        base=sha(earlier.__file__),
        result=pin,
        isolated=tested,
        comparisons=counts,
        switches=route,
        intervals=intervals,
        cost=receipt(unit, clock),
    )
    write(OUT, summary)
    print("terminal", sha(OUT), summary, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
