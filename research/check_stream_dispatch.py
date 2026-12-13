"""Rebuild the sparse choices, glyph tapes and matched family intervals independently."""

from __future__ import annotations
from collections import Counter, defaultdict
from binascii import crc32
from hashlib import sha256
import struct
from time import perf_counter
import sys
import numpy as np

from research import grade_stream_dispatch as evaluate
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

trial = evaluate.run
check = evaluate.reference
OUTPUT = evaluate.RESULT.with_name("verification.json")


def select(x, w):
    # Independently hash every ordered run, including otherwise unlabelled strokes.
    tokens = [sha256(struct.pack("<II", g.width, g.height) + g.rgba).digest() for g in x.cells]
    seq = [sha256(b"start:dispatch/1").digest(), *tokens, sha256(b"end:dispatch/1").digest()]
    acc = Counter()
    for i in range(len(seq)):
        for length in range(1, min(4, len(seq) - i) + 1):
            key = crc32(b"".join(seq[i : i + length]))
            acc[key % 16384] += 1 if (key // 16384) % 2 == 0 else -1
    denom = max(1, sum(t * t for t in acc.values())) ** 0.5
    ids = list(acc)
    scores = np.array([acc[k] for k in ids], dtype=np.float64) @ w[ids] / denom + w[-1]
    p = np.exp(scores - max(scores))
    return trial.ARMS[int(np.argmax(scores))], p / p.sum()


def rebuild(joint, pack, inputs, memory, info, w):
    q, roster, pages, starting = inputs
    visits, additional, actions, extra = memory
    folder = trial.ROOT / pack
    log = info["replay"][pack]
    records = iter(load_rows(evaluate.LOCAL / (pack + ".jsonl.gz"), log["ledger"]))
    picture_bank = []
    for j, page in enumerate(pages + extra):
        fields = trial.docs.reopen(joint, trial.docs.FOLDER if j < len(pages) else folder, page["sha"])
        images = {}
        for glyph in fields.cells:
            if glyph.text is None:
                images.setdefault((glyph.width, glyph.height, glyph.rgba), glyph)
        assert [v.digest for v in images.values()] == page["bank"]
        picture_bank.append(list(images.values()))

    def decode(call, bank, kind, idx):
        expected = next(records)
        assert expected["phase"] == kind and expected["id"] == idx == call["id"]
        result = check.audit.reconstruct(call, "native", joint, bank)
        assert all(expected[k] == v for k, v in result.items())
        return result

    titles = []
    prob = 0.0
    chosen = read(trial.RELEASE)["panels"][pack]["assets"]["choices.jsonl.gz"]
    audit = load_rows(folder / "choices.jsonl.gz", chosen)
    stack, shelves = trial.docs.openbooks()
    with stack:
        for i, (req, visit, decision) in enumerate(zip(q, visits, audit, strict=True)):
            source = trial.restored(joint, pack, req)
            selected, p = select(source, w)
            assert selected == decision["selected"] == visit["call"]["route"]
            prob = max(
                prob,
                max(
                    abs(a - decision["probabilities"][name])
                    for a, name in zip(p, trial.ARMS, strict=True)
                ),
            )
            ans = decode(visit["call"], [], "title", i)
            key = ans["raw"] if ans["stop"] == "eos" else None
            r = roster[req["article"]]
            obj = shelves[r["repository"]].lookup(key)
            token = sha256(obj.text().encode()).hexdigest() if obj else None
            assert token == visit["record"] and visit["equivalent"] == (r["record"] == token)
            titles.append(dict(key=key, record=token))
    assert prob < 1e-12
    lookup = {}
    replies = {}
    for j, (r, a) in enumerate(zip(starting + additional, actions, strict=True)):
        k = r["index"], r["view"]
        assert k not in lookup and a["route"] == visits[k[0]]["call"]["route"]
        lookup[k] = j
        replies[j] = decode(a, picture_bank[r["article"]], "reply", j)
    assert next(records, None) is None
    for i, p in enumerate(visits):
        if p["equivalent"]:
            lookup[i, "consult"] = lookup[i, "given"]
    assert (
        len(lookup) == log["logical"] and len(titles) == log["titles"] and len(actions) == log["replies"]
    )
    return titles, lookup, replies, prob


def summarize(records, previous, summary, control):
    counts = intervals = 0
    for kind in summary:
        prior = {}
        for r in previous:
            if r["cohort"] == kind:
                prior[r["arm"], r["selection"], r["family"], r["task"], r["language"]] = r["grade"][
                    "main"
                ]
        groups = defaultdict(list)
        for r in records:
            if r["cohort"] != kind:
                continue
            z = "all" if kind in ("test", "dev") else ("en", "zh")[r["language"]]
            groups[r["selection"], z, r["family"]].append(r)
        n = summary[kind]["families"]
        draws = np.random.default_rng(125391).integers(0, n, size=(10000, n))
        matrix = np.zeros((10000, n), np.int16)
        np.add.at(matrix, (np.arange(10000)[:, None], draws), 1)
        for v, info in summary[kind]["views"].items():
            for z, record in info.items():
                lists = [
                    sorted(entries, key=lambda x: x["task"])
                    for (view, lang, _), entries in sorted(groups.items())
                    if (view, lang) == (v, z)
                ]
                assert len(lists) == n and all(len(a) == (1 if kind == "plain" else 2) for a in lists)
                for field, value in record["both"].items():
                    present = np.array([all(r["grade"][field] for r in pair) for pair in lists])
                    assert present.sum() == value
                    counts += 1
                y = np.array([[item["grade"]["main"] for item in pair] for pair in lists])
                assert y.sum(0).tolist() == record["each"]
                for a, stats in record["changes"].items():
                    p = np.array(
                        [
                            all(prior[a, v, r["family"], r["task"], r["language"]] for r in group)
                            for group in lists
                        ]
                    )
                    check.contrast(y.all(1), p, stats, matrix)
                    intervals += 1

    def delta(target, view, key):
        return summary[target]["views"][view][key]["both"]["main"]

    passed = True
    for z in ("en", "zh"):
        for k in ("history", "fresh"):
            passed &= (
                delta(k, "consult", z) >= 224
                and delta(k, "given", z) - delta(k, "moved", z) <= 16
                and delta(k, "donor", z) == 0
            )
        passed &= (
            delta("fresh", "consult", z)
            >= control["fresh"]["readers"]["early"]["consult"]["main"][z]["complete"] - 6
        )
        passed &= delta("order", "given", z) >= (237 if z == "en" else 187)
    passed &= delta("dev", "consult", "all") >= 82 and delta("test", "consult", "all") >= 54
    for k, v, z in (("test", "consult", "all"), ("order", "given", "en")):
        passed &= summary[k]["views"][v][z]["changes"]["early"]["interval"][0] > 0
    return counts, intervals, passed


def main(freeze, pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and sha(evaluate.RESULT) == pin and not OUTPUT.exists()
    result = read(evaluate.RESULT)
    assert result["freeze"] == freeze and result["bindings"] == evaluate.anchors()
    _, sources, traces = trial.verify(freeze)
    w = np.load(trial.fit.FILE, allow_pickle=False)
    joint = trial.docs.language()[1]
    outputs = {p: rebuild(joint, p, sources[p], traces[p], result, w) for p in trial.trial.PACKS}
    labels = check.earlier.checked_labels()
    samples = list(load_rows(evaluate.LOCAL / "ledger.jsonl.gz", result["grades"]))
    seen = set()
    caps = Counter()
    routes = defaultdict(Counter)
    for r in samples:
        name = r["cohort"]
        pack = "fresh" if name in ("fresh", "plain") else "original"
        i, v = r["question"], r["selection"]
        assert (pack, i, v) not in seen
        seen.add((pack, i, v))
        titles, table, replies, _ = outputs[pack]
        j = table[i, v]
        assert j == r["reply"]
        saved = traces[pack][2][j]
        assert saved["route"] == r["route"]
        if v == "consult":
            routes[name][r["route"]] += 1
        over = name in ("dev", "test") and len(saved["actions"]) >= 113
        if over:
            caps[name] += 1
        assert r["over"] == over and r["grade"]["main"] == (r["raw_main"] and not over)
        orig = dict(r, grade=dict(r["grade"], main=r["raw_main"]))
        check.inspect(orig, titles[i], replies[j], labels)
    assert len(samples) == len(seen) == result["n"] == sum(len(z[1]) for z in outputs.values())
    assert routes == result["routes"] and caps == result["excess_logical"]
    counts, intervals, passed = summarize(
        samples, evaluate.existing(), result["metrics"], read(evaluate.before.RESULT)["metrics"]
    )
    assert passed == result["decision"]["approved_for_browser"]
    write(
        OUTPUT,
        dict(
            freeze=freeze,
            result=pin,
            records=len(samples),
            questions=sum(len(z[0]) for z in outputs.values()),
            max_probability_error=float(max(z[3] for z in outputs.values())),
            physical_answers=sum(len(z[2]) for z in outputs.values()),
            counts=counts,
            intervals=intervals,
            meets_criteria=passed,
            bindings={f: sha(f) for f in check.GRADED + ["research/check_stream_dispatch.py"]},
            cost=receipt(cg, start),
        ),
    )
    print("checked", sha(OUTPUT), counts, intervals, passed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
