"""Join held QASPER answers after prompt and visual decision verification."""

from collections import defaultdict
import math
from zipfile import ZipFile

import numpy as np

from equisymbol.visual_dialogue import reading
from research.scientific_reading import study as sc, papers, grade as old
from . import study as s, sources as p, seal
from .study import c

METHODS = (*s.ARMS, "root")
STATS = ("exact", "f1", "supported", "supported_f1")
PAIRS = (
    ("several", "single"),
    ("single", "picture"),
    ("gallery", "picture"),
    ("several", "gallery"),
    ("several", "bm25"),
    ("several", "other"),
    ("several", "root"),
)
SCORES = "outcomes.jsonl.gz"
DRAWS = 10000


def comparisons(names=PAIRS):
    return [("-".join(pair), pair[0], pair[1]) for pair in names]


def inputs(pin):
    d = s.read("seal", pin)
    assert d["verified"] and d["attempts"] == s.QUESTIONS * len(s.ARMS)
    seal.combine(d["source"], d["parts"])
    docs, where = p.source(d["source"])
    test = sc.read("check", s.CHECK)
    assert test["verified"]
    previous = sc.read("result", test["result"])
    return d, docs, where, previous


def references():
    corpus, original = papers.original("dev")
    assert (
        corpus
        == sc.read("roster", sc.read("read-camera", s.ARCHIVE)["roster"])["members"][
            "dev"
        ]
    )
    for i, (key, doc) in enumerate(original.items()):
        by_text = defaultdict(list)
        for j, text in enumerate(papers.fields(doc)):
            by_text[text].append(j)
        for j, task in enumerate(doc["qas"]):
            facts = [old.reference(a, by_text) for a in task["answers"]]
            yield (i, j, c.digest(key), c.digest(task["question_id"])), facts


def answer(x, facts, fields):
    out = dict(
        valid=x["valid"],
        raw_exact=0,
        raw_f1=0.0,
        exact=0,
        f1=0.0,
        supported=0,
        supported_f1=0.0,
        abstain=0,
    )
    if x["text"] and x["text"].strip():
        for r in facts:
            if not r["valid"]:
                continue
            match, ratio = old.agreement(x["text"], r["target"])
            out["raw_exact"] = max(match, out["raw_exact"])
            out["raw_f1"] = max(ratio, out["raw_f1"])
            if x["valid"]:
                out["abstain"] = int(old.tokens(x["text"]) == ["unanswerable"])
                out["exact"] = out["raw_exact"]
                out["f1"] = out["raw_f1"]
                if fields.intersection(r["sites"]):
                    out["supported"] = max(match, out["supported"])
                    out["supported_f1"] = max(ratio, out["supported_f1"])
    return out


def literal(x, evidence):
    line = x["text"] if x["valid"] else None
    return dict(
        fully_decoded=int(all(t is not None for t in evidence)),
        literal=int(bool(line) and any(line in t for t in evidence if t is not None)),
    )


def rows(d, docs, where, previous):
    main = s.rows(d, seal.ROWS)
    earlier = sc.rows(previous, "camera-" + old.LEDGER)
    with ZipFile(where) as prints:
        view = p.Gallery(prints)
        for index, (((i, j, k, v), facts), item, first) in enumerate(
            zip(references(), main, earlier, strict=True)
        ):
            assert index == item["serial"] and i == first["serial"] == item["article"]
            assert (
                k == item["paper"] == first["id"] and item["at"] == first["index"] == j
            )
            assert v == first["prompt"] == item["key"]
            request = docs[i]["calls"][j]
            choices = request["arms"]
            outcomes = {}
            positions = {}
            for method, x in item["replies"].items():
                req = choices[method]
                assert x["paper"] == req["paper"] and (x["paper"] != k) == (
                    method == "other"
                )
                support = set(x["fields"]) if method != "other" else set()
                outcome = answer(x, facts, support)
                words = []
                for y in req["fields"]:
                    identity = y["source"]["ink"]
                    if identity not in positions:
                        sample = reading.channel(view(y["source"]).visual)
                        positions[identity] = sample.spelling()
                    words.append(positions[identity])
                extra = literal(x, words)
                outcomes[method] = dict(
                    **outcome,
                    **extra,
                    route=x["route"],
                    steps=x["steps"],
                    stop=x["stop"],
                    sites=x["visual_sites"],
                    prefix=x["positions"],
                    size=x["marks"],
                    elapsed=x["elapsed"],
                )
            root = first["arms"]["match"]
            assert root["first"] == item["replies"]["several"]["fields"][0]
            outcomes["root"] = dict(
                valid=root["valid"],
                exact=root["exact"],
                f1=root["f1"],
                supported=root["joint_exact"],
                supported_f1=root["joint_f1"],
                abstain=root["unanswerable"],
            )
            assert root["hit5"] == int(
                bool(set(item["replies"]["several"]["fields"]) & set(first["sites"]))
            )
            yield dict(
                index=index,
                article=i,
                document=k,
                question=v,
                turn=j,
                kind=first["kind"],
                abstain=first["human_abstention"],
                repeat=first["repeat"],
                first=root["hit1"],
                top=root["hit5"],
                outcomes=outcomes,
            )


def subsets(example):
    yield "all"
    yield "type_" + example["kind"]
    if example["abstain"]:
        yield "annotated_abstention"
    if not example["repeat"]:
        yield "not_repeated"
    if example["first"]:
        yield "first"
    elif example["top"]:
        yield "deeper"
    else:
        yield "outside"
    if example["outcomes"]["several"]["route"] == "symbols":
        yield "projected"
    else:
        yield "kept_images"


def summarize(rows):
    n = len(rows)
    data = {}
    for k in METHODS:
        observations = [x["outcomes"][k] for x in rows]
        total = {
            a: math.fsum(r[a] for r in observations)
            for a in observations[0]
            if a not in ("route", "stop")
        }
        extras = {}
        if k != "root":
            clocks = [r["elapsed"] for r in observations]
            extras.update(
                symbols=sum(r["route"] == "symbols" for r in observations),
                capped=sum(r["stop"] == "cap" for r in observations),
                failed=sum(r["route"] == "unavailable" for r in observations),
                median_seconds=float(np.median(clocks)),
                p95_seconds=float(np.percentile(clocks, 95)),
            )
        data[k] = dict(
            counts=total,
            means={a: v / n for a, v in total.items()},
            **extras,
            right_abstention=sum(
                int(r["abstain"] and x["abstain"])
                for r, x in zip(observations, rows, strict=True)
            ),
        )
    return dict(questions=n, papers=len({x["document"] for x in rows}), methods=data)


def deltas(data, groups=s.SIZE, count=DRAWS):
    size = np.bincount([x["article"] for x in data], minlength=groups)
    assert size.shape == (groups,) and min(size) > 0
    values = np.array(
        [
            [
                float(x["outcomes"][a][k]) - float(x["outcomes"][b][k])
                for _, a, b in comparisons()
                for k in STATS
            ]
            for x in data
        ]
    )
    summed = np.zeros((groups, values.shape[1]))
    np.add.at(summed, [x["article"] for x in data], values)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = []
    for i in range(0, count, 200):
        ids = rng.integers(groups, size=(min(count - i, 200), groups))
        draws.append(summed[ids].sum(1) / size[ids].sum(1)[:, None])
    ci = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0, method="linear")
    out = {}
    j = 0
    for name, _, _ in comparisons():
        out[name] = {}
        for key in STATS:
            v = values[:, j]
            out[name][key] = dict(
                delta=math.fsum(v) / len(v),
                ci=ci[:, j].tolist(),
                gains=int((v > 0).sum()),
                losses=int((v < 0).sum()),
            )
            j += 1
    return out


def decide(comparisons, all_cases):
    def lower(arm, k="f1"):
        return comparisons["several-" + arm][k]["ci"][0] > 0

    checks = dict(
        answer=lower("root"),
        evidence=lower("root", "supported_f1"),
        donor=lower("other"),
        single=comparisons["several-single"]["f1"]["delta"] >= 0,
        legible=all_cases["methods"]["several"]["means"]["valid"] >= 0.95,
    )
    return dict(
        uses_five=lower("single"), criteria=checks, application=all(checks.values())
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.path("seal"),
        sc.R / "grade.py",
        sc.R / "papers.py",
        sc.path("result"),
        c.check(sc.ARCHIVE, sc.SOURCE),
    )
    d, docs, where, previous = inputs(pin)
    observations = list(rows(d, docs, where, previous))
    assert len(observations) == s.QUESTIONS
    groups = defaultdict(list)
    for x in observations:
        for key in subsets(x):
            groups[key].append(x)
    summary = {k: summarize(v) for k, v in groups.items()}
    diffs = deltas(observations)
    outcome = decide(diffs, summary["all"])
    print("criteria", outcome, flush=True)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        summary=summary,
        contrasts=diffs,
        decision=outcome,
        files={SCORES: c.rows(s.W / SCORES, observations)},
        draws=DRAWS,
        seed=s.SEED,
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
