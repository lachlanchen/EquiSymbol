"""Independent count from the decoded page, reply reconstruction and family-level tests."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
from research import check_stream_dispatch as original, grade_stream_article_signal as grade
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

evaluate = grade.base
check = evaluate.reference
trial = evaluate.run
OUTPUT = grade.RESULT.with_name("verification.json")


def rebuild(joint, pack, inputs, memory, info, w, routes, weights):
    q, roster, pages, starting = inputs
    visits, additional, actions, extra = memory
    folder = trial.ROOT / pack
    log = info["replay"][pack]
    records = iter(load_rows(grade.LOCAL / (pack + ".jsonl.gz"), log["ledger"]))
    sizes = []
    picture_bank = []
    for j, page in enumerate(pages + extra):
        fields = trial.docs.reopen(joint, trial.docs.FOLDER if j < len(pages) else folder, page["sha"])
        images = {}
        for glyph in fields.cells:
            if glyph.text is None:
                images.setdefault((glyph.width, glyph.height, glyph.rgba), glyph)
        assert [v.digest for v in images.values()] == page["bank"]
        picture_bank.append(list(images.values()))
        sizes.append(sum(g.text is None for g in fields.cells) if page["record"] else None)

    def decode(call, bank, kind, idx):
        expected = next(records)
        assert expected["phase"] == kind and expected["id"] == idx == call["id"]
        result = check.audit.reconstruct(call, "native", joint, bank)
        assert all(expected[k] == v for k, v in result.items())
        return result

    titles = []
    choices = []
    prob = 0.0
    chosen = read(trial.RELEASE)["panels"][pack]["assets"]["choices.jsonl.gz"]
    audit = load_rows(folder / "choices.jsonl.gz", chosen)
    stack, shelves = trial.docs.openbooks()
    with stack:
        for i, (req, visit, decision) in enumerate(zip(q, visits, audit, strict=True)):
            source = trial.restored(joint, pack, req)
            selected, p = original.select(source, w)
            choices.append((selected, p))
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
        assert k not in lookup
        seen = routes[j]
        label, p = choices[k[0]]
        n = sizes[r["article"]]
        updated = np.array(p, dtype="f8")
        if n is not None:
            assert 0 <= n <= 6
            for c in range(3):
                updated[c] *= (int(weights[n, c]) + 1) / (int(sum(weights[:, c])) + 7)
            updated /= updated.sum()
        assert seen["initial"] == label and seen["count"] == n
        assert seen["selected"] == a["route"] == trial.ARMS[int(updated.argmax())]
        assert seen["index"] == k[0]
        prob = max(
            prob, max(abs(updated[c] - seen["probabilities"][name]) for c, name in enumerate(trial.ARMS))
        )
        lookup[k] = j
        replies[j] = decode(a, picture_bank[r["article"]], "reply", j)
    assert next(records, None) is None
    for i, p in enumerate(visits):
        if p["equivalent"]:
            lookup[i, "consult"] = lookup[i, "given"]
    assert (
        len(lookup) == log["logical"] and len(titles) == log["titles"] and len(actions) == log["replies"]
    )
    assert prob < 1e-12
    return titles, lookup, replies, prob


def compare(current, control, reference):
    earlier = {evaluate.main_key(r): r for r in control}
    assert len(earlier) == len(control) == len(current)
    groups = defaultdict(lambda: defaultdict(list))
    changed = 0
    for v in current:
        item = evaluate.main_key(v)
        old = earlier[item]
        if v["route"] != old["route"]:
            changed += 1
        else:
            assert v == old
        key = (
            v["cohort"],
            v["selection"],
            "all" if v["cohort"] in ("dev", "test") else ("en", "zh")[v["language"]],
        )
        groups[key][v["family"]].append((old["grade"]["main"], v["grade"]["main"]))
    done = 0
    updated = {}
    for (cohort, view, language), pairs in groups.items():
        raw = np.array([pairs[i] for i in sorted(pairs)], dtype=np.int16)
        assert raw.shape[1] == (1 if cohort == "plain" else 2)
        previous, new = raw.prod(1).T
        d = new - previous
        n = len(d)
        counts = np.zeros((10000, n), np.int16)
        rng = np.random.default_rng(125393)
        np.add.at(counts, (np.arange(10000)[:, None], rng.integers(0, n, (10000, n))), 1)
        bounds = np.percentile((counts @ d) / n, [2.5, 97.5]).tolist()
        assert reference[cohort][view][language] == dict(
            n=n,
            initial=int(previous.sum()),
            revised=int(new.sum()),
            gains=int(sum(d > 0)),
            losses=int(sum(d < 0)),
            interval=bounds,
            delta=float(d.mean()),
        )
        done += 1
        if cohort == "fresh" and view == "consult":
            updated[language] = (int(d.sum()), bounds[0] > 0)
    assert set(updated) == {"en", "zh"}
    return (
        done,
        changed,
        min(r[0] for r in updated.values()) >= -6 and any(r[1] for r in updated.values()),
    )


def main(freeze, pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and sha(grade.RESULT) == pin and not OUTPUT.exists()
    result = read(grade.RESULT)
    assert result["freeze"] == freeze and result["bindings"] == grade.bindings()
    rec, sources, traces, routes = grade.run.verify(freeze)
    assert rec["fit"] == result["fit"]
    w = np.load(trial.fit.FILE, allow_pickle=False)
    weights = np.array(read(grade.run.fit.ARTIFACT)["counts"], np.int64)
    joint = trial.docs.language()[1]
    outputs = {
        p: rebuild(joint, p, sources[p], traces[p], result, w, routes[p], weights)
        for p in grade.run.PACKS
    }
    labels = check.earlier.checked_labels()
    samples = list(load_rows(grade.LOCAL / "ledger.jsonl.gz", result["grades"]))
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
    counts, intervals, passed = original.summarize(
        samples, evaluate.existing(), result["metrics"], read(evaluate.before.RESULT)["metrics"]
    )

    initial = list(load_rows(evaluate.LOCAL / "ledger.jsonl.gz", read(evaluate.RESULT)["grades"]))
    delta, changed, new_pass = compare(samples, initial, result["contrasts"])
    assert changed == result["changes"]
    assert (passed and new_pass) == result["decision"]["approved_for_browser"]
    write(
        OUTPUT,
        dict(
            freeze=freeze,
            result=pin,
            records=len(samples),
            questions=sum(len(x[0]) for x in outputs.values()),
            max_probability_error=float(max(x[3] for x in outputs.values())),
            physical_answers=sum(len(x[2]) for x in outputs.values()),
            route_changes=changed,
            counts=counts,
            old_intervals=intervals,
            additional_intervals=delta,
            meets_criteria=bool(passed and new_pass),
            cost=receipt(cg, start),
        ),
    )
    print("checked", sha(OUTPUT), counts, delta, passed and new_pass, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
