"""Authenticated, independent recount of visual selections, individual letters, and paired intervals."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
import math
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np

from research import grade_stream_hands as paired, grade_stream_individual as single
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

SCRIPT = "research/check_stream_hands.py"
trial = paired.trial
REPORT = trial.HERE / "verification.json"


def view(cells):
    return tuple((g.width, g.height, sha256(g.rgba).digest()) for g in cells.cells)


def check_reading(s, word, marks, grade):
    counts = Counter()
    for a, b in zip(s, word, strict=True):
        k = "edited" if a in marks else "unaffected"
        counts[k] += 1
        counts[k + "_correct"] += int(a == b)
    for k in ("edited", "unaffected"):
        assert grade[k] == dict(all=counts[k], correct=counts[k + "_correct"])


def check_answer(reply, expected, original, targets, marked, passage, transcribed, pixels, mixed):
    assert bool(reply) == expected["valid"]
    if not reply:
        assert not any(expected.values())
        return
    begin, end = paired.audit.coordinate(b64decode(reply["code"], validate=True))
    assert (
        begin == expected["first"] == reply["left"]
        and end == begin + expected["length"] == reply["right"]
    )
    mask = any(c in marked for c in passage[begin:end])
    mis = any(passage[i] in marked and transcribed[i] != passage[i] for i in range(begin, end))
    equal = bool(original and (begin, end) == (original["left"], original["right"]))
    assert expected["uses_mark"] == mask and mis == expected["mistaken_mark"]
    assert expected["same_address"] == equal and expected["changed_return"] == (
        equal and mask and not mixed
    )
    assert expected["reading_exact"] == (transcribed[begin:end] in targets)
    assert expected["exact"] == (pixels[begin:end] in expected_pictures(passage, targets, pixels))


def expected_pictures(text, targets, pixels):
    return {pixels[i : i + len(s)] for i in range(len(text)) for s in targets if text.startswith(s, i)}


def recount_rows(pin):
    data = read(paired.OUT)
    assert data["script"] == sha(paired.SCRIPT) and data["freeze"] == pin
    release, methods = trial.checked(pin)
    fixed = release["bindings"]
    public = list(load_rows(paired.LEDGER, data["ledger"]))
    info, changed = trial.earlier.closed(fixed["prior"])
    _, old = trial.run.verify(info["original"])
    src = trial.data
    texts = src.cases.panel.inputs(src.cases.data.SOURCES)
    assert sha(src.cases.panel.KEY) == read(src.cases.panel.REPORT)["references"]
    targets = read(src.cases.panel.KEY)
    _, joint = src.lexicon()
    count = Counter()
    with ZipFile(src.LOCAL / "pages.zip") as images:
        fetch = trial.pages(images, joint)
        for j, (item, r) in enumerate(zip(src.inputs(fixed["sources"]), public, strict=True)):
            qid = r["index"]
            doc = r["doc"]
            assert (item["index"], item["doc"], item["slot"]) == (qid, doc, r["slot"])
            assert r["lang"] == texts[doc]["language"]
            marks = set(item["edits"])
            field = [old[qid], changed[2 * j], changed[2 * j + 1]]
            question = texts[doc]["questions"][r["slot"]]
            text = texts[doc]["context"]
            answers = targets[doc]["labels"][r["slot"]]
            for pos, name in enumerate(trial.VIEWS):
                seq = methods["hands"][3 * j + pos]
                assert seq["edition"] == name and seq["initial"] == qid
                q, p = fetch(seq)
                assert len(q) == len(question) and len(p) == len(text)
                pixels = view(p)
                for mode in paired.EYES:
                    base = field if mode == "field" else methods[mode][3 * j : 3 * j + 3]
                    seen = base[pos]
                    assert (seq["source"], seq["question"]) == (seen["source"], seen["question"])
                    x = r["editions"][name][mode]
                    check_reading(question, seen["words"][0], marks, x["question"])
                    check_reading(text, seen["words"][1], marks, x["passage"])
                    count["reading_positions"] += len(q) + len(p)
                    for arm in paired.ARMS:
                        check_answer(
                            seen["arms"][arm],
                            x["answers"][arm],
                            base[0]["arms"][arm],
                            answers,
                            marks,
                            text,
                            seen["words"][1],
                            pixels,
                            pos == 0,
                        )
                        count["answers"] += 1
    assert len(public) == 344 and count["answers"] == 344 * 27
    return public, count


def approx(a, b):
    assert math.isclose(a, b, abs_tol=2e-14, rel_tol=0), (a, b)


def verify_block(block, label, stats):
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
    for control, gains in stats["gains"].items():
        assert set(gains) == set(arrays[control]) == set(arrays["hands"])
        for key, r in gains.items():
            differences = np.subtract(arrays["hands"][key], arrays[control][key])
            n = int(r["n"])
            assert differences.shape == (n,)
            draws = np.random.default_rng(125397).choice(differences, (10000, n))
            ci = np.quantile(draws.sum(1) / n, [0.025, 0.975])
            for a, b in zip(
                [math.fsum(differences) / n, *ci], [r["mean"], r["lower"], r["upper"]], strict=True
            ):
                approx(a, b)
            intervals += 1
    return intervals


def verify_decisions(rows, count, data):
    for lang, views in data["results"].items():
        block = [row for row in rows if row["lang"] == lang]
        assert all(
            a["doc"] == b["doc"] and (a["slot"], b["slot"]) == (0, 1)
            for a, b in zip(block[::2], block[1::2], strict=True)
        )
        for edition, values in views.items():
            count["intervals"] += verify_block(block, edition, values)
        xx = views["mixed"]["readers"]

        def rate(which):
            return sum(xx[which][part]["correct"] for part in ("edited", "unaffected")) / sum(
                xx[which][part]["all"] for part in ("edited", "unaffected")
            )

        delta = views["matched"]["gains"]["print"]
        gates = data["decision"]["by_language"][lang]
        assert gates["gains"] == (delta["edited"]["lower"] > 0)
        assert gates["spelling_retained"] == (rate("print") - rate("hands") <= 0.01)
        assert gates["improved_answers"] == (delta["native"]["lower"] > 0)
        assert gates["retained"] == all(
            v["native"]["mean"] >= -0.02
            for name in ("mixed", "matched")
            for v in views[name]["gains"].values()
        )
    claims = data["decision"]
    gates = list(claims["by_language"].values())
    assert len(gates) == 2 and claims["reading"] == all(
        x["gains"] and x["spelling_retained"] for x in gates
    )
    assert claims["eligible"] == (claims["reading"] and all(x["retained"] for x in gates))
    assert claims["answer"] == all(x["improved_answers"] for x in gates)
    assert count["intervals"] == 96


def verify_isolated(meta):
    assert sha(single.SCRIPT) == meta["script"]
    source = single.source
    manifest = read(single.measure.OUT)
    assert sha(single.measure.OUT) == meta["images"] and manifest["prior"] == sha(trial.OUT)
    vocab = source.alphabet()
    table = {c: i for i, c in enumerate(vocab)}
    assert len(vocab) == len(table) == 34840
    trained = np.memmap(source.FOLDER / "rows.bin", dtype=source.RECORD, mode="r")
    labels = set(trained["label"].tolist())
    groups = defaultdict(list)
    cameras = defaultdict(set)
    states = load_rows(single.measure.OUTPUT, manifest["ledger"])
    grades = load_rows(single.LEDGER, meta["ledger"])
    for row, obs in zip(grades, states, strict=True):
        assert all(obs[k] == row[k] for k in obs)
        assert row["expected"] == table.get(chr(row["codepoint"]), -1)
        assert row["in_bank"] == (row["expected"] in labels)
        cameras[row["camera"]].add(row["codepoint"])
        groups[row["source"]].append(row)
        if row["source"] != "EMNIST":
            groups["history"].append(row)
    checked = 0
    for name, score in (meta["collections"] | dict(history=meta["history"])).items():
        items = groups[name]
        weights = Counter(k["codepoint"] for k in items)
        assert len(items) == score["all"] and len(weights) == score["types"]
        assert sum(k["expected"] >= 0 for k in items) == score["covered"]
        assert sum(k["in_bank"] for k in items) == score["trained"]
        assert sum(len(cameras[k["camera"]]) > 1 for k in items) == score["ambiguous_views"]
        for m in single.measure.ARMS:
            tally = Counter()
            fractions = []
            for k in items:
                value, confidence, gap = k["readings"][m]
                good = int(value) == k["expected"]
                high = confidence >= 0.90
                tally["correct"] += good
                tally["ties"] += gap == 0
                tally["trained_correct" if k["in_bank"] else "untrained_correct"] += good
                tally["high_probability"] += high
                tally["high_probability_correct"] += good and high
                if good:
                    fractions.append(1 / weights[k["codepoint"]])
                if m != "hands":
                    hand = k["readings"]["hands"][0] == k["expected"]
                    tally["gain"] += hand and not good
                    tally["loss"] += good and not hand
            if m != "hands":
                assert {p: tally.pop(p) for p in ("gain", "loss")} == score["changes"][m]
            for metric, z in tally.items():
                assert score[m][metric] == z
            approx(score[m]["accuracy"], tally["correct"] / len(items))
            approx(score[m]["balanced_accuracy"], math.fsum(fractions) / len(weights))
        if name != "history":
            checked += len(items)
    assert checked == 130024
    return checked


def main(pair_pin, character_pin):
    t = perf_counter()
    cg = cpu()
    if (
        not __debug__
        or REPORT.exists()
        or sha(paired.OUT) != pair_pin
        or sha(single.OUT) != character_pin
    ):
        raise ValueError("Supply authentic receipts of both releases")
    data = read(paired.OUT)
    rows, count = recount_rows(data["freeze"])
    verify_decisions(rows, count, data)
    print("paired", count, flush=True)
    count["individual"] = verify_isolated(read(single.OUT))
    write(
        REPORT,
        dict(
            script=sha(SCRIPT),
            paired=pair_pin,
            isolated=character_pin,
            checks=count,
            decision=data["decision"],
            cost=receipt(cg, t),
        ),
    )
    print("verified", sha(REPORT), count, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
