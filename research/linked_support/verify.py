"""Independent reference alignment, order ratios, scores, risks and paired intervals."""

from collections import Counter
from math import factorial, log, log1p, exp
import re
import string
import sys
from zipfile import ZipFile

import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import study as s, emit, grade
from .study import c


def canonical(s):
    return " ".join(
        re.sub(
            r"\b(?:the|an|a)\b",
            " ",
            s.lower().translate(str.maketrans("", "", string.punctuation)),
        ).split()
    )


def label(event, paper, points, raw):
    key = event["ref"]
    question = paper["identifiers"][key["slot"]]
    body = raw[paper["corpus"]][paper["document"]]["paragraphs"][paper["paragraph"]]
    q = next(item for item in body["qas"] if c.digest(item["id"]) == question)
    assert c.digest(paper["passage"]) == key["id"]
    text = event["reply"]["text"]
    same = place = False
    trace = event["trace"]
    if text and text.strip():
        boxes = trace["boxes"] or []
        found = set()
        if paper["ordinal"] == key["source"] and boxes and points:
            for i, (cell, mark) in enumerate(
                zip(points["boxes"], paper["passage"], strict=True)
            ):
                if mark.isspace():
                    continue
                x, y = cell[:2]
                if any(a <= x < b and r <= y < z for a, r, b, z in boxes):
                    found.add(i)
        for fact in q["answers"]:
            word = "".join(" " if z.isspace() else z for z in fact["text"])
            if not word.strip() or canonical(word) != canonical(text):
                continue
            same = True
            start = fact["answer_start"]
            if start < 0 or paper["passage"][start : start + len(word)] != word:
                continue
            wanted = {start + i for i, g in enumerate(word) if not g.isspace()}
            shared = len(wanted.intersection(found))
            place |= bool(
                wanted
                and 5 * shared >= 4 * len(wanted)
                and 5 * shared >= 4 * len(found)
            )
    return bool(q["answers"]), same, place


def independent(q, p, len_answer, conf):
    odds = max(1e-6, min(1 - 1e-6, conf))
    vals = [log(odds / (1 - odds)), log(len(p)), log(len(q)), log(len_answer)]
    values = Counter(q)
    for k in (2, 4, 8, 12):
        if k > min(len(p), len(q)):
            vals.extend([0.0, 0.0])
            continue
        windows = Counter(p[i : i + k] for i in range(len(p) - k + 1))
        m = len(q) - k + 1
        matched = 0
        total = 0
        for i in range(m):
            piece = q[i : i + k]
            if piece not in windows:
                continue
            matched += 1
            order = factorial(len(q)) // factorial(len(q) - k)
            repetitions = 1
            for point, n in Counter(piece).items():
                count = values[point]
                repetitions *= factorial(count) // factorial(count - n)
            total += windows[piece] * order / repetitions
        vals += [matched / m, log1p(total / (m * (len(p) - k + 1)))]
    return np.asarray(vals)


def verify_scores(classifiers, bank, step, receipt):
    def read(k):
        h = step[k]["sha"]
        value = bank.read(h)
        assert c.digest(value) == h
        return tuple(
            (g.width, g.height, g.rgba)
            for g in Carrier.receive(lexicon(), value).ink.cells
        )

    if step is None or step["start"] is None:
        assert not receipt["scores"] and not receipt["accepted"]
        return 0.0
    p = read("page")
    q = read("question")
    size = step["end"] - step["start"]
    assert size == step["answer"]["marks"]
    peak = step["probability"]
    f = independent(q, p, size, peak)
    alt = independent(q, p[::-1], size, peak)
    err = 0.0
    scores = {"quotes": 1.0, "review": 0.0, "peak": peak}
    for key, a in [("strength", f[:4]), ("link", f), ("reverse", alt)]:
        m = classifiers["link" if key == "reverse" else key]
        z = ((a - m["mean"]) / m["scale"]) @ m["weight"] + m["intercept"]
        scores[key] = exp(-np.logaddexp(0.0, -z))
    for k, v in scores.items():
        err = max(err, abs(receipt["scores"][k] - v))
    assert set(receipt["accepted"]) == {k for k, u in scores.items() if u * 4 > 3}
    return err


def intervals(groups, collections, seed):
    generator = np.random.default_rng(seed)
    done = []
    for name in collections:
        chunks = {}
        for r in groups:
            if r["corpus"] != name:
                continue
            score = 4 * int(r["supported"]) - 3
            slot = chunks.setdefault(r["cluster"], np.zeros(len(grade.POLICIES) + 1))
            slot[0] += 1
            slot[1:] += np.asarray(
                [score * (k in r["accepted"]) for k in grade.POLICIES]
            )
        count = len(chunks)
        run = 1 if name == "squad" else 4
        raw = np.stack(list(chunks.values()))
        picks = generator.integers(count, size=(10000, (count + run - 1) // run))
        selection = np.repeat(picks, run, axis=1)[:, :count]
        selection += np.arange(count) % run
        sample = np.vstack((raw.sum(0), raw[selection % count].sum(1)))
        done.append((sample[:, 1:2] - sample[:, 2:]) / sample[:, 0:1])
    delta = np.add.reduce(done) / len(done)
    return {
        k: [w[0], *np.quantile(w[1:], [0.025, 0.975])]
        for k, w in zip(grade.POLICIES[1:], delta.T, strict=True)
    }


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "grade.py",
        s.R / "verify.py",
        s.R / "emit.py",
        c.check(s.path("result"), pin),
    )
    report = s.read("result", pin)
    rows = list(s.rows(report, grade.LOG))
    docs, pixels, events, advice = grade.loaded(report["seal"])
    out = s.read("read", s.read("seal", report["seal"])["read"])
    fit = s.read("fit", out["fit"])
    notes = grade.originals()
    err = 0.0
    with ZipFile(s.file(out, emit.CACHE)) as bank:
        for event, policy, r in zip(events, advice, rows, strict=True):
            key = event["ref"]
            i = key["position"]
            assert all(
                r[k] == key[k] for k in ("position", "slot", "view", "corpus", "id")
            )
            assert docs[i]["cluster"] == r["cluster"] and r["part"] == event["part"]
            assert (
                policy["scores"] == r["scores"] and policy["accepted"] == r["accepted"]
            )
            err = max(
                err, verify_scores(fit["estimators"], bank, event["trace"], policy)
            )
            y = label(event, docs[i], pixels[i, key["view"]]["items"][0], notes)
            assert y == (r["has_answer"], r["exact"], r["supported"])
    tests = 0
    for name, collections, seed in [
        ("main", ("wiki", "reddit"), 30270128),
        ("stress", ("squad",), 30270129),
    ]:
        values = intervals(rows, collections, seed)
        for k in values:
            err = max(
                err,
                float(np.max(abs(np.array(values[k]) - report["contrasts"][name][k]))),
            )
            tests += 1
    assert err < 1e-10 and tests == 10
    groups = report["summary"]
    for key, panel in groups.items():
        picked = [
            r
            for r in rows
            if {
                "main": r["corpus"] != "squad",
                "stress": r["corpus"] == "squad",
                "intact": r["part"] == "intact",
                "other": r["part"] == "other",
                "wiki": r["corpus"] == "wiki",
                "reddit": r["corpus"] == "reddit",
                "page": r["part"] == "intact" and r["view"] == "page",
                "phone": r["part"] == "intact" and r["view"] == "phone",
                "positive": r["corpus"] == "squad" and r["has_answer"],
                "impossible": not r["has_answer"],
            }[key]
        ]
        for k, v in panel.items():
            accepted = [r for r in picked if k in r["accepted"]]
            hits = sum(r["supported"] for r in accepted)
            assert (
                len(picked) == v["n"]
                and len(accepted) == v["accepted"]
                and hits == v["supported"]
            )
            assert v["value"] == (4 * hits - 3 * len(accepted)) / len(picked)
    main = groups["main"]["link"]
    deploy = (
        all(
            report["contrasts"]["main"][k][1] > 0
            for k in ("strength", "peak", "review")
        )
        and groups["intact"]["link"]["accepted"] >= 192
        and main["accepted"] > 0
        and 5 * main["supported"] >= 4 * main["accepted"]
        and groups["other"]["link"]["accepted"] <= 19
        and groups["stress"]["link"]["value"]
        >= max(0.0, groups["stress"]["strength"]["value"])
    )
    assert report["decision"]["application"] == deploy
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        calls=len(rows),
        max_error=err,
        intervals=tests,
        decision=report["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
