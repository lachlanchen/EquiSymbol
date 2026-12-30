"""Independent reference alignment, order ratios, scores, risks and paired intervals."""

from math import log, log1p
import re
import string
import sys
from zipfile import ZipFile

import numpy as np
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


def verify_scores(scales, step, receipt):
    from scipy.special import expit, logsumexp

    if step is None or step["word"] is not None:
        assert (
            not receipt["scores"]
            and not receipt["accepted"]
            and receipt["measure"] is None
        )
        return 0.0
    n = step["page"]["marks"]
    q = step["question"]["marks"]
    w = step["end"] - step["start"]
    peak = step["probability"]
    p = np.clip(peak, 1.0e-6, 1.0 - 1.0e-6)
    features = [log(p) - log1p(-p), log(n), log(q), log(w)]
    signal = next(r for r in step["signals"] if r["end"] > step["start"])
    inputs = signal["scores"]
    # Independent literal expansion to all question sites.
    local_values = np.repeat(inputs["local"], signal["width"])
    a = np.repeat(inputs["average"], signal["width"])
    assert len(local_values) == len(a) == q
    values = {"local": logsumexp(local_values) - log(q), "average": np.mean(a)}
    assert receipt["measure"]["range"][0] == int(np.argmax(local_values))
    predictions = {"review": 0.0, "quotes": 1.0, "peak": peak}
    for k, m in scales.items():
        x = features if k == "strength" else [*features, values[k]]
        x = (np.array(x) - m["mean"]) / m["scale"]
        predictions[k] = expit(np.dot(x, m["weight"]) + m["intercept"])
    assert set(predictions) == set(receipt["scores"])
    assert sorted(k for k, v in predictions.items() if v > 0.75) == sorted(
        receipt["accepted"]
    )
    return float(max(abs(v - receipt["scores"][k]) for k, v in predictions.items()))


def check_fit(fit):
    from scipy.special import expit
    from . import source, train

    raw = list(s.rows(fit, train.RECORDS))
    src = s.read("source", fit["source"])
    with np.load(s.file(src, source.TRAIN), allow_pickle=False) as info:
        assert len(raw) == 43934
        for label, key in (
            ("id", "items"),
            ("group", "group"),
            ("calibration", "reserved"),
            ("negative", "absent"),
        ):
            assert np.array_equal([r[label] for r in raw], info[key])
    calibration = [r for r in raw if r["calibration"] and r["proposed"]]
    assert len(calibration) == fit["comparison"]["proposed"]
    y = np.asarray([row["match"] for row in calibration], float)
    assert not any(r["match"] for r in raw if r["negative"])
    residual = {}
    for mode, m in fit["calibration"].items():
        X = []
        for row in calibration:
            z = min(max(row["peak"], 1e-6), 1 - 1e-6)
            x = [np.log(z / (1.0 - z)), *np.log([row["n"], row["q"], row["width"]])]
            X.append(x if mode == "strength" else x + [row["scores"][mode]])
        X = (np.array(X) - m["mean"]) / m["scale"]
        assert abs(X.mean(0)).max() < 1e-10 and abs(X.std(0) - 1).max() < 1e-10
        g = expit(X @ m["weight"] + m["intercept"]) - y
        residual[mode] = float(max(abs(g.sum()), abs(g @ X + m["weight"]).max()))
        assert residual[mode] < 1.0e-5
    return residual


def intervals(groups, collections, seed):
    generator = np.random.default_rng(seed)
    done = []
    for name in collections:
        chunks = {}
        for r in groups:
            if r["corpus"] != name:
                continue
            score = 4 * int(r["supported"]) - 3
            slot = chunks.setdefault(
                r["cluster"] if name == "squad" else r["position"],
                np.zeros(len(grade.POLICIES) + 1),
            )
            slot[0] += 1
            slot[1:] += np.asarray(
                [score * (k in r["accepted"]) for k in grade.POLICIES]
            )
        count = len(chunks)
        run = 1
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
        s.R / "train.py",
        s.R / "emit.py",
        c.check(s.path("result"), pin),
    )
    report = s.read("result", pin)
    rows = list(s.rows(report, grade.LOG))
    docs, pixels, events, advice = grade.loaded(report["seal"])
    out = s.read("read", s.read("seal", report["seal"])["read"])
    fit = s.read("fit", out["fit"])
    residual = check_fit(fit)
    notes = grade.originals()
    err = 0.0
    with ZipFile(s.file(out, emit.CACHE)) as bank:
        assert bank.testzip() is None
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
            err = max(err, verify_scores(fit["calibration"], event["trace"], policy))
            y = label(event, docs[i], pixels[i, key["view"]]["items"][0], notes)
            assert y == (r["has_answer"], r["exact"], r["supported"])
    tests = 0
    for name, collections, seed in [
        ("main", ("wiki", "reddit"), 30270201),
        ("stress", ("squad",), 30270201),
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
    inc = report["contrasts"]
    a = {k: r["local"] for k, r in groups.items()}
    deploy = (
        min(inc["stress"][k][1] for k in ("strength", "peak", "review")) > 0
        and inc["main"]["review"][1] > 0
        and inc["main"]["strength"][1] > -0.03
        and 20 * a["intact"]["accepted"] >= 3 * a["intact"]["n"]
        and 10 * a["positive"]["accepted"] >= a["positive"]["n"]
        and all(10 * a[k]["accepted"] <= a[k]["n"] for k in ("impossible", "other"))
        and all(
            5 * a[k]["supported"] >= 4 * a[k]["accepted"] > 0
            for k in ("stress", "main")
        )
    )
    assert report["decision"]["aggregation"] == (inc["stress"]["average"][1] > 0)
    assert report["decision"]["application"] == deploy
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        calls=len(rows),
        max_error=err,
        calibration_gradient=residual,
        intervals=tests,
        decision=report["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
