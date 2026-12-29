"""Second pass from the private optical addresses and verified physical replies."""

from ast import literal_eval
from base64 import b64decode
from collections import defaultdict
from fractions import Fraction
from math import isclose
from statistics import fmean
import sys
import unicodedata

import numpy as np
from equisymbol.document_eye import library, observe, volume_store
from research.reading_paths import parity
from . import rank, write, seal, score, study as d
from .study import c

STAGE = "check"


def ballot(values):
    return sorted(range(1, len(values) + 1), key=lambda i: -values[i - 1])


def blend(x, y):
    units = [
        Fraction(1, x.index(i) + 2) + Fraction(1, y.index(i) + 2)
        for i in range(1, len(x) + 1)
    ]
    return ballot(units)


def replay(release):
    checked, totals = seal.replay(release)
    index = d.read("rank", release["rank"])
    dense, eye, plan, original, books = rank.inputs(index["vectors"])
    ordered = d.rows(index, rank.RANKINGS)
    pinset = [r["row"] for r in checked]
    assert pinset == [r["row"] for r in ordered] and len(set(pinset)) == len(ordered)
    audit = dict(optical=0.0, vector=0.0, reverse=0.0)
    count = 0
    votes = {}
    for src, book in zip(original, books, strict=True):
        directory, _ = volume_store.read(
            d.file(eye, book["name"]), book=src["sha"], reader=eye["reader"]
        )
        models, _ = library.weights(eye["reader"])
        directory = directory.index
        prior = parity.counts([directory])
        with np.load(
            d.file(dense, f'vectors/volume-{src["group"]:03d}.npz'), allow_pickle=False
        ) as z:
            pg = z["pages"]
            dims = {k: z[k] for k in ("picture", "typed")}
        for j, item in enumerate(book["answers"]):
            rankrow = ordered[count]
            assert item["row"] == rankrow["row"] == pinset[count]
            signal = b64decode(item["signal"], validate=True)
            assert c.digest(signal) == item["marks"]
            marks = np.frombuffer(signal, "<f4").reshape(-1, observe.CHANNELS)
            features, _ = directory.features(marks)
            true = parity.reverse([directory], prior, marks)[0]
            compare = {
                "chain": true,
                "full": models["full"].scores(features),
                "bigram": features[:, 0] + features[:, 4],
            }
            result = {}
            for k, values in compare.items():
                native = np.array(
                    [-np.inf if x is None else x for x in item["scores"][k]]
                )
                assert np.array_equal(np.isfinite(values), np.isfinite(native))
                mask = np.isfinite(native)
                delta = np.max(abs(native[mask] - values[mask]), initial=0)
                key = "reverse" if k == "chain" else "optical"
                audit[key] = max(audit[key], float(delta))
                assert delta < 1e-9
                result[k] = ballot(native)
            for k, x in dims.items():
                raw = pg @ x[j]
                smooth = pg.astype(np.float64) @ x[j].astype(np.float64)
                audit["vector"] = max(audit["vector"], float(np.max(abs(raw - smooth))))
                assert audit["vector"] < 2e-6
                result[k] = ballot(smooth)
                result["joint_" + k] = blend(result["chain"], result[k])
            for k, ordinals in result.items():
                assert rankrow["results"][k]["order"] == ordinals
            assert set(result) == set(d.METHODS)
            votes[item["row"]] = result
            count += 1
    assert count == plan["requests"]
    return checked, votes, audit, totals


def strict(t):
    return " ".join(unicodedata.normalize("NFKC", t or "").casefold().split())


def book(t):
    letters = unicodedata.normalize("NFKC", t or "").casefold()
    out = []
    for j, ch in enumerate(letters):
        if ch.isspace():
            continue
        if unicodedata.category(ch)[0] == "P":
            before = j > 0 and letters[j - 1].isdecimal()
            after = j + 1 < len(letters) and letters[j + 1].isdecimal()
            if not (after and (ch == "-" or before and ch in ".,:/")):
                continue
        out.append(ch)
    return "".join(out)


def grades(replies, choices, keys):
    rows = []
    for item in replies:
        idx = item["row"]
        key = keys[idx]
        (page,) = set(literal_eval(key["evidence_pages"]))
        ok = 0 < page <= item["pages"]
        arms = item["arms"]
        seen = set(d.ALL if ok else d.METHODS)
        assert set(arms) == seen
        metrics = {}
        for method in d.ALL:
            content = arms.get(method)
            answer = content["reply"] if content else {}
            rank = 0
            if method in d.METHODS:
                assert content["page"] == choices[idx][method][0]
                if ok:
                    rank = choices[idx][method].index(page) + 1
            elif ok:
                if method == "given":
                    assert content["page"] == page
                else:
                    assert (
                        content["page"]
                        == 1 + (page - 1 + item["pages"] // 2) % item["pages"]
                    )
                if content["page"] == page:
                    rank = 1
            completed = bool(
                answer.get("valid") and answer.get("stop") in ("close", "stop")
            )
            text = answer.get("text")

            def matched(normalize):
                return (
                    completed
                    and bool(normalize(text))
                    and normalize(text) == normalize(key["answer"])
                )

            exact = matched(strict)
            easy = matched(book)
            metrics[method] = dict(
                complete=completed,
                one=rank == 1,
                five=0 < rank < 6,
                ten=0 < rank < 11,
                rr=1 / rank if rank else 0.0,
                answer=exact,
                book_answer=easy,
                joint=exact and rank == 1,
                book_joint=easy and rank == 1,
            )
        rows.append(
            dict(
                group=item["group"],
                row=idx,
                tags=sorted(set(literal_eval(key["evidence_sources"]))),
                format=key["answer_format"],
                valid=ok,
                answers=metrics,
            )
        )
    return rows


def validate(rows, report):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["answers"])
    assert report["documents"] == len(groups) and report["requests"] == len(rows)
    means = {}
    for k, box in report["counts"].items():
        for e, value in box.items():
            assert isclose(sum(r["answers"][k][e] for r in rows), value, abs_tol=1e-12)
            means[k, e] = np.asarray(
                [
                    sum(float(m[k][e]) for m in group) / len(group)
                    for group in groups.values()
                ]
            )
            assert abs(fmean(means[k, e]) - report["equal"][k][e]) < 1e-12
    draw = np.random.Generator(np.random.PCG64(512119)).integers(
        0, len(groups), (10000, len(groups))
    )
    pairs = [("given", "displaced", "answer", report["supplied_minus_displaced"])]
    for a, targets in report["paired"].items():
        for b, events in targets.items():
            for event, record in events.items():
                pairs.append((a, b, event, record))
    for a, b, event, test in pairs:
        effect = means[a, event] - means[b, event]
        v = np.quantile(effect[draw].sum(1) / len(groups), [0.025, 0.975])
        assert abs(effect.mean() - test["mean"]) < 1e-12 and np.allclose(
            v, [test["low"], test["high"]], atol=1e-12, rtol=0
        )
        signs = [
            int(r["answers"][a][event]) - int(r["answers"][b][event]) for r in rows
        ]
        assert signs.count(1) == test["gains"] and signs.count(-1) == test["losses"]
    for k, decisions in report["positive"].items():
        checks = set(["full", "bigram"])
        if k.startswith("joint_"):
            checks.update(["chain", k.split("_")[1]])
        for e, test in decisions.items():
            valid = (
                len(groups) >= 48
                and k not in checks
                and means[k, e].mean() > 0.5
                and 2 * report["counts"][k][e] > len(rows)
            )
            if valid:
                valid = all(report["paired"][k][j][e]["low"] > 0 for j in checks)
            assert test == valid
    return len(pairs)


def main(pin):
    t, bind = d.begin(
        STAGE,
        d.R / "check.py",
        d.R / "score.py",
        d.path("result"),
        d.path("seal"),
        d.R / "seal.py",
        d.path("write"),
        parity.CPP,
        "research/reading_paths/parity.py",
        *write.FILES,
    )
    report = d.read("result", pin)
    closed = d.read("seal", report["seal"])
    release = d.read("write", closed["write"])
    base, choices, drift, verified = replay(release)
    assert base == d.rows(closed, seal.ROWS)
    observed = grades(base, choices, c.read(d.V2_FILE, d.V2))
    assert observed == d.rows(report, score.ROWS)
    n = validate(observed, report["all"]) + validate(
        [r for r in observed if r["valid"]], report["valid"]
    )
    for tag, data in report["source_tags"].items():
        items = [r for r in observed if tag in r["tags"]]
        assert len(items) == data["n"]
        for k, fields in data["counts"].items():
            for m, x in fields.items():
                assert x == sum(r["answers"][k][m] for r in items)
    d.publish(
        STAGE,
        t,
        bind,
        result=pin,
        totals=verified,
        intervals=n,
        max_abs_error=drift,
        rankings=len(choices) * len(d.METHODS),
        positive=report["all"]["positive"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
