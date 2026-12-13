"""Check original coordinates, EQG payloads, action IDs and paired decisions without a network."""

import base64
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
import sys
import time
from functools import lru_cache
import numpy as np

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_exchange import loads
from research import check_stream_question_transfer as earlier
from research import grade_stream_referents as grade
from research import emit_stream_deictic as output
from research import score_stream_referents as measure
from research.stream_referents import PUB, HOME, SOURCE, RESERVE, ANSWERS, h
from research.stream_legend import ASSETS, sha, read, write
from research.stream_shelf import reader
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

REPORT = PUB / "verification.json"
PLAN = PUB / "plan.md"
SEED = 841202
METHODS = ("spell", "student", "independent", "paired")


def observation(folder, i, sig, field):
    file = folder / f"{i:04d}.jsonl.gz"
    meta = file.with_suffix(".seal")
    assert sha(meta) == sig
    d = read(meta)
    assert sha(file) == d[field]
    with gzip.open(file) as f:
        return json.load(f)


def pixels(j, pack):
    result = j.read(loads(base64.b64decode(pack, validate=True), j))
    assert all(a == b == 0 for a, b in result.errors)
    return result.cells


def check_ink(j, raw, table, request, source, position, idx, name):
    cut = raw["call"]["selected"]
    a, b = cut["begin"], cut["end"]
    literal = pixels(j, raw["title"])
    assert (
        cut["field"] == "question"
        and cut["pixels"] == literal.fingerprint == source.take(range(a, b)).fingerprint
    )
    names = request["pieces"]
    k = position[idx]
    ix = next(q for q, v in enumerate(names) if isinstance(v, int) and v // 2 == k)
    goal = table[names[ix]]["digest"]
    assert source.cells[sum(len(s) if isinstance(s, str) else 1 for s in names[:ix])].digest == goal
    return dict(
        span=len(literal) == 1 and literal.cells[0].digest == goal,
        single=len(literal) == 1,
        unread=raw["call"]["raw"] is None,
    )


def audit(pin):
    summary = read(grade.REPORT)
    assert __debug__ and sha(grade.REPORT) == pin and sha(output.FREEZE) == summary["freeze"]
    assert sha(measure.REPORT) == summary["measurements"] and sha(earlier.NATIVE) == earlier.NATIVE_HASH
    assert summary["seed"] == SEED and summary["draws"] == 10000
    lex = [base64.b64decode(word) for word in read(earlier.NATIVE)["bytes"]]
    j = Joint(Alphabet.native(Spellings(Tiles.load()), StreamCodec.load(ASSETS / "bytes.json")))
    assert len(lex) == 16368 and list(j.alphabet.words) == lex
    seal = read(output.FREEZE)
    a = read(RESERVE)
    assert sha(ANSWERS) == a["answers"] and sha(SOURCE) == a["sources"]
    source, gold = read(SOURCE), read(ANSWERS)
    assert sha(output.history.FREEZE) == output.OLD
    previous = read(output.history.FREEZE)
    texts, meta = read(earlier.TRUTH), read(earlier.PANEL)
    assert sha(earlier.TRUTH) == meta["truth"]
    prints = Counter()
    collected = []
    records = load_rows(measure.SCORES, read(measure.REPORT)["scores"])
    with ExitStack() as stack:
        books = {side: stack.enter_context(reader(side, pictures=False)) for side in ("fit", "test")}
        assert {k: r.identity for k, r in books.items()} == seal["meta"]["settings"]["indices"]
        for n, (sig, rec) in enumerate(zip(seal["files"], records, strict=True)):
            prior = n < len(previous["files"])
            i = n if prior else n - len(previous["files"])
            defined = meta["cases"][i] if prior else a["cases"][i]
            item = rec["item"]
            phase = "repeated" if prior else "additional"
            assert item["phase"] == phase and item["i"] == i
            task = defined["route" if prior else "task"]
            assert item["task"] == task
            x = observation(HOME / "emissions" / phase, i, sig, "sha")
            raw = (
                observation(earlier.HOME / "records", i, previous["files"][i], "rows") if prior else None
            )
            if prior:
                assert x["streams"] == raw["streams"]
            streams = [pixels(j, wire) for wire in x["streams"]]
            prints["requests"] += 1
            prints["input_cells"] += sum(len(s) for s in streams)
            kind = task in ("ink", "replaced")
            arms = METHODS[1:] if kind else METHODS
            assert tuple(x["results"]) == tuple(rec["rows"]) == arms
            db = books[defined["index"] if prior else "fit"]
            if prior:
                head = texts["words"][i]
                assert h(head) == defined["title"] and head == rec["key"]
                assert rec["id"] == defined["ordinal"] and rec["cluster"] == defined.get(
                    "pair", rec["id"]
                )
            else:
                gi = gold["keys"][i]
                src = gold["entries"][gi]
                head = src["raw"]["c"]
                assert rec["id"] == gi and defined["pair"] == rec["cluster"] == gi // 2
                assert rec["lang"] == ("en", "zh")[defined["z"]]
                request = source["questions"][i]
                assert h(repr(request["pieces"])) == defined["digest"]
                if not kind:
                    assert rec["key"] == head
            reference = db.lookup(head)
            for k in arms:
                obs = x["results"][k]
                home = x
                if "archive" in obs:
                    assert k in METHODS[:2] and prior
                    home = raw
                    obs = raw["results"][k]
                elif "reply" in obs:
                    prints["physical_writer"] += 1
                if kind:
                    vote = check_ink(j, obs, source["pictures"], request, streams[0], gold["keys"], i, k)
                    assert vote == rec["rows"][k]
                    prints["raw_returns"] += 1
                    continue
                title = obs["literal"]
                if k == "spell":
                    if title is not None:
                        assert obs["call"]["raw"] == title and obs["call"]["reply"]["stop"] == "eos"
                else:
                    where = obs["call"]["selected"]
                    org = streams[0 if where["field"] == "question" else 1]
                    selected = org.take(range(where["begin"], where["end"]))
                    assert pixels(j, obs["title"]).fingerprint == selected.fingerprint == where["pixels"]
                    assert title == obs["call"]["raw"]
                    prints["ranges"] += 1
                doc = db.lookup(title) if title is not None else None
                assert obs["found"] == (doc.head if doc else None) and obs["entry"] == (
                    h(doc.text()) if doc else None
                )
                grade_row = dict(
                    title=head == title,
                    entry=bool(doc and reference and doc.head == reference.head),
                    returned=doc is not None,
                )
                if task in (*earlier.ALTERNATIVE, "stages", "name"):
                    origin = obs
                    if "reuse" in obs:
                        mark = obs["reuse"]
                        if mark.startswith("prev:"):
                            home = raw
                            mark = mark[5:]
                        origin = home["results"][mark]
                    assert (origin["entry"], origin["found"]) == (obs["entry"], obs["found"])
                    payload = origin["reply"]
                    visual = pixels(j, payload["visual"])
                    assert rec["detail"][k]["output"] == visual.fingerprint
                    prints["complete_records"] += 1
                    prints["answer_cells"] += len(visual)
                    if task == "name":
                        sentence, _, end, valid = earlier.decode(payload, lex)
                        grade_row.update(
                            ended=end,
                            valid=valid,
                            name=head in sentence,
                            cited=bool(grade_row["entry"] and earlier.cited(reference, sentence)),
                        )
                        if k != "spell":
                            seq = request["pieces"]
                            assert seq[1] != seq[3] and head in (seq[1], seq[3])
                            index = len(seq[0]) if seq[1] == head else len("".join(seq[:3]))
                            grade_row["span"] = (where["begin"], where["end"]) == (index, index + 1)
                    else:
                        if prior:
                            text = texts["art"][defined["ordinal"]]
                        else:
                            assert rec["reverse"] == i % 2
                            text = dict(src, targets=src["targets"][:: (-1 if i % 2 else 1)])
                        grade_row.update(
                            earlier.fields(payload, lex, text, head, reference, grade_row["entry"])
                        )
                assert rec["rows"][k] == grade_row, (n, k)
                prints["queries"] += 1
            collected.append(rec)
    assert prints["physical_writer"] == sum(seal["written"].values())
    return summary, collected, prints


@lru_cache(6)
def resampling(n):
    return np.random.default_rng(SEED).choice(n, size=(10000, n), replace=True)


def recount(out, records):
    tests = Counter()

    def check(q, rows):
        nonlocal tests
        for key, unit in q.items():
            vectors = defaultdict(list)
            clusters = []
            for group, ms in rows:
                clusters.append(group)
                for arm, v in ms.items():
                    if key in v:
                        vectors[arm].append(v[key])
            names = list(dict.fromkeys(clusters))
            assert len(rows) == unit["questions"] and len(names) == unit["clusters"]
            assert set(vectors) == set(unit["total"])
            for arm, v in vectors.items():
                assert sum(v) == unit["total"][arm] and abs(np.mean(v) - unit["rate"][arm]) < 1e-12
                tests["totals"] += 1
            if "paired_minus" not in unit:
                continue
            cluster_id = np.array([names.index(k) for k in clusters])
            samples = resampling(len(names))
            denominator = (
                np.bincount(cluster_id)[samples].sum(1) if len(names) != len(clusters) else len(clusters)
            )
            for arm, stats in unit["paired_minus"].items():
                diff = np.asarray(vectors["paired"], float) - np.asarray(vectors[arm], float)
                assert [stats["gain"], stats["loss"]] == [
                    int(np.count_nonzero(diff > 0)),
                    int(np.count_nonzero(diff < 0)),
                ]
                assert abs(float(diff.mean()) - stats["delta"]) < 1e-12
                if np.ptp(diff) == 0:
                    ci = [float(diff[0])] * 2
                else:
                    sample = np.bincount(cluster_id, weights=diff)[samples].sum(1) / denominator
                    ci = np.percentile(sample, [2.5, 97.5]).tolist()
                np.testing.assert_allclose(ci, stats["interval"], atol=1e-12, rtol=0)
                tests["intervals"] += 1

    older = defaultdict(list)
    newer = defaultdict(list)
    for r in records:
        route = r["item"]["task"]
        item = (r["cluster"], r["rows"])
        if r["item"]["phase"] == "repeated":
            older[route].append(item)
            if r["part"] == "typed" and route == "direct-zh":
                older["typed"].append(((r["id"] - 128) // 2, r["rows"]))
        else:
            newer[route, r["lang"]].append(r)

    def same(parts):
        (group, first) = parts[0]
        assert all(g == group for g, v in parts)
        # The replacement side supplies only a title lookup. Both sides must
        # contain every tested measurement. check() below requires the exact
        # panels and denominators for every declared measurement.
        assert all(t.keys() == first.keys() for _, t in parts)
        return group, {
            arm: {
                k: all(t[arm][k] for _, t in parts)
                for k in set.intersection(*(set(t[arm]) for _, t in parts))
            }
            for arm in first
        }

    for k, report in out["repeated"].items():
        if k in earlier.CROSS:
            left, right = earlier.CROSS[k]
            a = older["typed"] if left == "direct-zh/typed" else older[left]
            b = older[right]
            check(report, [same(v) for v in zip(a, b, strict=True)])
        else:
            check(report, older[k])
    for lang, v in out["stages"].items():
        source = newer["stages", lang]
        seq = [(r["cluster"], r["rows"]) for r in source]
        check(v["original"], seq[::2])
        check(v["reversed"], seq[1::2])
        check(v["both"], [same(seq[j : j + 2]) for j in range(0, len(seq), 2)])
        for k, report in v["exposure"].items():

            def includes(row):
                if k in ("earlier_fit", "earlier_dev"):
                    return row["prior"]["part"] == k[8:]
                return row["prior"]["fit"]["group"] == (k == "seen_by_writer")

            check(report, [s for s, r in zip(seq[::2], source[::2], strict=True) if includes(r)])
    joint = []
    for kind in ("name", "ink"):
        for lang in ("en", "zh"):
            raw = newer[kind, lang]
            seq = [(r["cluster"], r["rows"]) for r in raw]
            info = out["contrasts"][kind + "/" + lang]
            check(info["individual"], seq)
            for i in (0, 1):
                check(info["by_cue"][i], seq[i::2])
            both = [same(seq[j : j + 2]) for j in range(0, len(seq), 2)]
            orders = [same([seq[j + i], seq[j + 2 + i]]) for j in range(0, len(seq), 4) for i in (0, 1)]
            four = [same(seq[j : j + 4]) for j in range(0, len(seq), 4)]
            check(info["both_cues"], both)
            check(info["both_orders"], orders)
            check(info["four"], four)
            joint.append(four)
    for lang in ("en", "zh"):
        seq = [(r["cluster"], r["rows"]) for r in newer["replaced", lang]]
        info = out["contrasts"]["replaced/" + lang]
        check(info["individual"], seq)
        check(info["both"], [same(seq[j : j + 2]) for j in range(0, len(seq), 2)])
    joint_report = out["contrasts"]
    avg = []
    complete = []
    for rows in zip(*joint, strict=True):
        avg.append(
            (rows[0][0], {k: dict(mean=sum(v[k]["span"] for n, v in rows) / 4) for k in METHODS[1:]})
        )
        complete.append(
            (rows[0][0], {k: dict(all=all(v[k]["span"] for n, v in rows)) for k in METHODS[1:]})
        )
    check(dict(mean=joint_report["average_four"]), avg)
    check(dict(all=joint_report["sixteen"]), complete)
    return tests


def main(pin):
    t = time.perf_counter()
    cpu_root = cpu()
    assert __debug__ and not REPORT.exists() and sha(grade.REPORT) == pin
    summary, records, counts = audit(pin)
    totals = recount(summary, records)
    result = summary["decision"]
    stats = summary["repeated"]
    p, q = "paired", "student"
    ch = summary["stages"]
    comp = summary["contrasts"]
    assert result["training_effect"] == (
        comp["average_four"]["paired_minus"]["independent"]["interval"][0] > 0
    )
    eligibility = [
        ch[k]["original"]["main"]["paired_minus"]["spell"]["interval"][0] > t
        for k, t in (("zh", 0), ("en", -0.03))
    ]
    eligibility.extend(
        rec["four"]["span"]["rate"][p] >= 0.9
        for k, rec in comp.items()
        if k.startswith(("name/", "ink/"))
    )
    for method in ("listed", "absent", "dureader", "both_origins"):
        obj = stats[method]["title"]["rate"]
        eligibility.append(max(obj[q], obj["spell"]) - obj[p] <= 0.05 + 1e-10)
    false = stats["absent"]["returned"]["total"]
    eligibility.append(false[p] - false[q] <= 2)
    assert len(eligibility) == 11 and all(eligibility) == result["option"]
    write(
        REPORT,
        dict(
            checker=sha(__file__),
            helpers=sha("research/check_stream_question_transfer.py"),
            result=pin,
            freeze=summary["freeze"],
            counts=counts,
            metrics=totals,
            decision=result,
            cost=receipt(cpu_root, t),
        ),
    )
    print(sha(REPORT), counts, totals, result)


if __name__ == "__main__":
    main(*sys.argv[1:])
