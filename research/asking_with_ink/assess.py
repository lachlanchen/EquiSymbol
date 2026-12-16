"""Reconstruct complete return pixels first, then grade the fixed requests."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
import sys
import numpy as np

from research import score_ilm_library as legacy, score_stream_written_illustrations as official
from research.glyph_law.student import retention as old
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write
from . import train as t, illustrate as issue

SEED = 603032
DRAWS = 10000
ARM = "guided"
GUIDED = "bdf2481d734729000e25b147e5fd489abf67232f3571b1805580f973d08770fe"
POINTER = "ce922dfc1058c5c8bfb382bdb86241730582db4308586253455a689891599dcd"
OUTPUT = t.PUBLIC / "reading.json"
ANSWERS = t.PRIVATE / "reading.jsonl.gz"
RESULT = t.PUBLIC / "result.json"
GRADES = t.PRIVATE / "outcomes.jsonl.gz"
CODE = [
    *old.CODE,
    *legacy.CODE,
    "research/asking_with_ink/assess.py",
    "research/read_stream_written_answers.py",
    "research/grade_stream_dialogue.py",
    "research/asking_with_ink/illustrate.py",
]


def program():
    return {p: sha(p) for p in sorted(set(CODE))}


def limits(root, started):
    elapsed = perf_counter() - started
    peak = int((root / "memory.peak").read_text())
    swap = int((root / "memory.swap.peak").read_text())
    assert not swap and elapsed < 2700
    return dict(seconds=elapsed, peak=peak, swap=swap)


def inspect(doc, visits, registry, events):
    source = issue.old.plan.Sources()
    frozen = issue.old.pen.visual.Interpreter.load(doc["bindings"]["interpreter"])
    calls = load_rows(issue.RETURNS, doc["returns"])
    requests = issue.inputs(source, registry, visits)
    for i, ((request, header), raw) in enumerate(zip(requests, calls, strict=True)):
        assert header == {k: v for k, v in raw.items() if k != "reply"}
        assert (request is not None) == (raw["reply"] is not None)
        reply = None
        if request is not None:
            reply = official.reader.recover(request, raw["reply"])
            assert issue.old.record.write(request.page, reply) == raw["reply"]
        answer = official.reader.inspect(reply, frozen, source.joint.known)
        events.update(
            observations=1,
            actions=answer["actions"],
            cells=answer["cells"],
            generated=answer["emissions"],
            low=answer["low"],
            images=len(answer["images"]),
        )
        events["stop_" + answer["stop"]] += 1
        yield dict(**header, answer=answer)
        if (i + 1) % 128 == 0:
            print("recovered", i + 1, flush=True)


def extract(pin):
    start = perf_counter()
    root = t.bounds(8, False)
    if OUTPUT.exists() or ANSWERS.exists():
        raise FileExistsError(ANSWERS)
    doc, saved, registry = issue.verified(pin)
    counters = Counter()
    signal = save_rows(ANSWERS, inspect(doc, saved, registry, counters))
    assert counters["observations"] == sum(1 for _ in load_rows(ANSWERS, signal)) == 1024
    write(
        OUTPUT,
        dict(freeze=pin, code=program(), signals=signal, events=counters, cost=limits(root, start)),
    )
    print("terminal", sha(OUTPUT), flush=True)


def baselines():
    previous = t.require(old.PUBLIC / "guided-reading.json", GUIDED)
    book = old.path(ARM, "books-grades")
    facts = {(x["example"], x["layout"]): x for x in load_rows(book, previous["ledgers"]["books"])}
    assert len(facts) == 4096
    release = t.require(legacy.RESULT, POINTER)
    earlier = list(load_rows(legacy.GRADES, release["grades"]))
    assert len(earlier) == 1024
    return facts, earlier


def examples(visits, answers):
    facts, other = baselines()
    _, questions, layouts = official.plan.books.projections(official.plan.transfer.SHEETS)
    cards = {x["example"]: x for x in layouts if x["layout"] == "intact"}
    labels = official.former.sources()
    assert len(labels) == 256 and len(cards) == 1024
    source = official.plan.Sources()
    for i, (q, v, item, previous) in enumerate(zip(questions, visits, answers, other, strict=True)):
        assert item["question"] == v["question"] and str(i) == item["uid"] == v["uid"]
        assert item["article"] == v["visit"].get("source") and item["status"] == v["visit"]["status"]
        family, lang, swap = q["index"], official.former.LANGUAGES[q["language"]], int(q["reverse"])
        assert i == family * 4 + 2 * q["language"] + swap == previous["uid"]
        assert (family, lang, swap) == tuple(previous[k] for k in ("family", "language", "reverse"))
        ref = official.visit_info(v["visit"])
        lab = labels[family]
        answer = item["answer"]
        scored = official.former.score("native", "intact", q, lab, answer, ref)
        assert scored["entry"] == (ref["record"] == lab[0]["record"])
        if scored["entry"]:
            actual = issue.located.restore(source.joint, v)
            assert actual == source.recall(cards[i]["article"]) and actual.fingerprint == item["article"]
        assert (
            not scored["main"]
            or scored["entry"]
            and scored["name"]
            and scored["tone"]
            and scored["pictures"]
            and scored["ended"]
        )
        if item["status"] != "found":
            assert not scored["main"] and not scored["entry"]
        controls = {}
        for k, field in (("guided", official.LOOKUP), ("given", "intact")):
            fact = facts[i, field]
            assert (fact["index"], fact["language"], int(fact["reverse"])) == (family, lang, swap)
            controls[k] = fact["writer"]
        controls["pointer"] = previous["grades"]["selected"]
        yield dict(
            uid=i,
            family=family,
            language=lang,
            reverse=swap,
            grades=dict(query=scored, **controls),
            entry_status=item["status"],
            answer=answer["hash"],
        )


def interval(d, indices):
    assert len(d) == len(indices[0]) == 256 and np.isfinite(d).all()
    samples = d[indices].mean(1)
    ci = np.quantile(samples, [0.025, 0.975])
    return dict(delta=float(d.mean()), ci=ci.tolist())


def summary(data):
    if len(data) != 1024 or [x["uid"] for x in data] != list(range(1024)):
        raise ValueError("Require all 1,024 original requests in order")
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = rng.integers(256, size=(DRAWS, 256))
    scores = {}
    for lang in ("en", "zh", "all"):
        group = [r for r in data if lang == "all" or r["language"] == lang]
        w = 4 if lang == "all" else 2
        assert len(group) == 256 * w and all(r["family"] == i // w for i, r in enumerate(group))
        matrices = {}
        by = {}
        for key in ("query", "guided", "given", "pointer"):
            flags = [r["grades"][key] for r in group]
            y = np.array([int(r["main"]) for r in flags], dtype=np.int8).reshape(256, w)
            matrices[key] = y
            by[key] = {k: sum(int(x[k]) for x in flags) for k in flags[0]}
            by[key].update(families_all=int(y.all(1).sum()), families_any=int(y.any(1).sum()))
        change = {}
        for key in ("guided", "given", "pointer"):
            diff = matrices["query"] - matrices[key]
            change[key] = dict(
                gain=int((diff == 1).sum()), loss=int((diff == -1).sum()), **interval(diff.mean(1), ids)
            )
        scores[lang] = dict(n=len(group), outcomes=by, query_minus=change)
    main = scores["all"]["outcomes"]
    passed = main["query"]["main"] * 3 >= 1024 and all(
        scores[k]["query_minus"]["guided"]["ci"][0] > 0 for k in ("en", "zh")
    )
    return scores, bool(passed)


def grade(pin, titles):
    start = perf_counter()
    root = t.bounds(8, False)
    if RESULT.exists() or GRADES.exists():
        raise FileExistsError(RESULT)
    readings = t.require(OUTPUT, pin)
    assert readings["code"] == program()
    doc, visits, _ = issue.verified(readings["freeze"])
    record = t.require(
        old.PUBLIC / "guided.json", "8922a6455f02b0388d507ab794ea4d94c4e11c17792a3bfa1abde4d388349eae"
    )
    assert (
        record["model"] == doc["bindings"]["writer"] and record["release"] == doc["bindings"]["guided"]
    )
    dev = t.require(t.PUBLIC / "titles.json", titles)
    assert dev["fit"] == doc["bindings"]["fit"]
    answers = list(load_rows(ANSWERS, readings["signals"]))
    assert len(answers) == 1024
    ledger = save_rows(GRADES, examples(visits, answers))
    results, passed = summary(list(load_rows(GRADES, ledger)))
    previous = results["all"]["outcomes"]
    assert [previous[k]["main"] for k in ("guided", "given", "pointer")] == [83, 477, 548]
    assert previous["pointer"]["entry"] == 934
    write(
        RESULT,
        dict(
            reading=pin,
            freeze=readings["freeze"],
            code=program(),
            titles=titles,
            guided=GUIDED,
            earlier=POINTER,
            ledger=ledger,
            seed=SEED,
            draws=DRAWS,
            results=results,
            decision=dict(
                illustrated_pass=passed,
                development_pass=dev["development_pass"],
                recommend=passed and dev["development_pass"],
            ),
            cost=limits(root, start),
        ),
    )
    print("terminal", sha(RESULT), flush=True)


if __name__ == "__main__":
    {"read": extract, "grade": grade}[sys.argv[1]](*sys.argv[2:])
