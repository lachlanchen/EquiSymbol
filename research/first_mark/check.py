"""Recount scores from packet pixels and interval bounds from story multiplicities."""

from collections import Counter, defaultdict
from itertools import islice
import sys
from zipfile import ZipFile

import numpy as np
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.continuing_ink import check as old, reserve
from . import grade as methods, study as s, emit
from .study import prior, c


def intervals(rows, report):
    groups = defaultdict(list)
    for r in rows:
        groups[r["title"]].append(
            [r["scores"][a]["f1"] - r["scores"][b]["f1"] for a, b in methods.LINKS]
        )
    sizes = np.asarray(list(map(len, groups.values())))
    differences = np.stack([np.sum(z, axis=0) for z in groups.values()])
    k = len(groups)
    gen = np.random.default_rng(30270144)
    counts = np.stack(
        [np.bincount(z, minlength=k) for z in gen.integers(0, k, (10000, k))]
    )
    srt = (counts @ differences) / (counts @ sizes)[:, None]
    srt.sort(axis=0)
    largest = 0.0
    for i, (a, b) in enumerate(methods.LINKS):
        rec = report[a + "-" + b]
        values = [r["scores"][a]["f1"] - r["scores"][b]["f1"] for r in rows]
        assert rec["wins"] == sum(d > 0 for d in values) and rec["losses"] == sum(
            d < 0 for d in values
        )
        largest = max(largest, abs(float(np.mean(values)) - rec["delta"]))
        for target, q in zip(rec["interval"], (0.025, 0.975), strict=True):
            j = int(q * 9999)
            w = q * 9999 - j
            value = (1 - w) * srt[j, i] + w * srt[j + 1, i]
            largest = max(largest, abs(target - value))
    return float(largest)


def normalized_training(answers, targets):
    needed = defaultdict(set)
    for t in targets:
        if len(t) >= 3:
            needed[len(t)].add(" ".join(t))
    # Only retain the requested substrings.
    found = set()
    first = {q[0] for q in targets if len(q) >= 3}
    for row in answers:
        words = old.words(row)
        for i, k in enumerate(words):
            if k in first:
                for n, choices in needed.items():
                    if (
                        n <= len(words) - i
                        and (key := " ".join(words[i : i + n])) in choices
                    ):
                        found.add(key)
    return found


def sources():
    src = prior.read("source", prior.read("materials", s.FIT)["source"])
    names = list(prior.records(src, reserve.INPUT))
    refs = list(prior.records(src, prior.SECRET))
    guide = {}
    for r, a in zip(names, refs, strict=True):
        assert r["id"] == a["id"]
        if r["group"] in s.TESTS:
            guide[r["id"]] = a["answers"]
    training = {
        r["answer"]
        for key in (reserve.QA, reserve.FABLE)
        for r in prior.records(src, key)
    }
    sub = normalized_training(
        training, {tuple(old.words(k)) for values in guide.values() for k in values}
    )
    return names, guide, training, sub


def matches(r, answers, training):
    seq = [" " + " ".join(old.words(r[k])) + " " for k in ("passage", "question")]
    for a in answers:
        keys = old.words(a)
        form = " ".join(keys)
        if len(keys) < 3 or form in training or any(" " + form + " " in t for t in seq):
            return False
    return True


def scores(result, archive, names, guide, training, sub):
    rows = list(s.records(result, methods.PATH))
    frozen = s.records(archive, emit.ROWS)
    parent = prior.read("result", prior.read("check", s.AUDIT)["result"])
    earlier = {r["id"]: r for r in prior.records(parent, "scores.jsonl.gz")}
    amount = 0
    joint = lexicon()
    with ZipFile(s.W / emit.ART) as z:
        for data, target in zip(
            rows, (r for r in names if r["group"] in s.TESTS), strict=True
        ):
            assert all(data[k] == target[k] for k in ("id", "title", "group"))
            gold = guide[target["id"]]
            past = earlier[target["id"]]
            hard = matches(target, gold, sub)
            absent = all(
                t not in training
                and t not in target["passage"]
                and t not in target["question"]
                for t in gold
            )
            assert data["sample"] == dict(
                all=True,
                new=not target["prior"],
                absent=absent,
                constructed=hard,
                new_constructed=hard and not target["prior"],
            )
            actual = {}
            for page, view in zip(
                islice(frozen, 3), ("clean", "stream", "displaced"), strict=True
            ):
                assert data["id"] == page["id"] and page["trial"] == view
                expected_index = (
                    target["donor"] if view == "displaced" else target["ordinal"]
                )
                assert page["source"] == expected_index
                for key, reply in page["arms"].items():
                    answer = reply.get("answer")
                    text = ""
                    if answer is not None:
                        payload = z.read(answer["sha"])
                        assert c.digest(payload) == answer["sha"]
                        tape = Carrier.receive(joint, payload)
                        assert not tape.corrections and not tape.unidentified
                        text = "".join(tape.characters)
                        assert text == answer["text"]
                        amount += 1
                    actual[key] = (text, reply["stop"])
                    v = old.grade(
                        reply,
                        text,
                        gold,
                        names[expected_index]["passage"],
                        target["question"],
                        training,
                    )
                    assert all(data["scores"][key][k] == v[k] for k in old.KEYS)
            assert set(actual) == set(s.RULES)
            for arm in ("root", "continue"):
                assert data["scores"][arm] == past["scores"]["stream_" + arm]
            assert all(
                int(actual[k] != actual["adapted"]) == d
                for k, d in data["different"].items()
            )
        assert next(frozen, None) is None
    return rows, amount


def main(pin):
    start = s.start(
        "check",
        s.path("result"),
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "check.py",
        prior.R / "check.py",
    )
    result = s.read("result", pin)
    seal = s.read("seal", result["seal"])
    archive = s.read("read", seal["read"])
    assert seal["verified"] and archive["control"] == s.CONTROL
    panel, nonempty = scores(result, archive, *sources())
    maxerr = 0.0
    checked = 0
    ok = Counter()
    for group, count in s.GROUPS.items():
        for key in methods.SETS:
            rs = [r for r in panel if r["group"] == group and r["sample"][key]]
            doc = result["groups"][group][key]
            assert len(rs) == doc["n"]
            if not rs:
                continue
            assert len(set(x["title"] for x in rs)) == doc["stories"]
            for name in methods.MODES:
                data = doc["scores"][name]
                local = [x["scores"][name] for x in rs]
                for k in ("f1", "lcs"):
                    maxerr = max(
                        maxerr, abs(data[k] - float(np.mean([a[k] for a in local])))
                    )
                for k in methods.MARKS:
                    assert data[k] == sum(x[k] for x in local)
            for name, num in doc["different"].items():
                assert num == sum(r["different"][name] for r in rs)
            maxerr = max(maxerr, intervals(rs, doc["paired"]))
            checked += len(methods.LINKS)
            if key == "all":
                assert len(rs) == count and doc["stories"] == 23
                low = {k: v["interval"][0] for k, v in doc["paired"].items()}
                for cand, swap in (
                    ("mixed", "displaced"),
                    ("adapted", "adapted_displaced"),
                ):
                    valid = doc["scores"][cand]["valid"]
                    passes = (
                        100 * valid >= 95 * count
                        and min(low[cand + "-" + r] for r in (swap, "root", "continue"))
                        > 0
                    )
                    passes = passes and (
                        cand != "mixed" or low["mixed-adapted"] > -0.01
                    )
                    assert passes == result["decision"]["by_split"][group][cand]
                    ok[cand] += int(passes)
                ok["gain"] += int(low["mixed-adapted"] > 0)
    choice = next((v for v in ("mixed", "adapted") if ok[v] == 2), None)
    assert choice == result["decision"]["application"]
    assert all(v == (ok[k] == 2) for k, v in result["decision"]["qualifies"].items())
    assert maxerr < 1e-9
    s.finish(
        "check",
        start,
        result=pin,
        questions=len(panel),
        answers=7 * len(panel),
        decoded=nonempty,
        intervals=checked,
        error=maxerr,
        decision=result["decision"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
