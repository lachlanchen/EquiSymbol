"""Recount the deployment decision from MLQA, raw replies and their stable addresses."""

import os
from pathlib import Path
import re
import sys
import unicodedata
import zipfile

import numpy as np
import orjson

from .study import E, R, W, c, start, publish


def norm(s):
    return unicodedata.normalize("NFKC", s).strip()


def originals(source):
    if "EQUISYMBOL_PASSAGES" in os.environ:
        z = Path(os.environ["EQUISYMBOL_PASSAGES"]) / "MLQA_V1.zip"
    else:
        from research.vision_paths import raw_root

        z = raw_root() / "mlqa/MLQA_V1.zip"
    wanted = {
        (p["lang"], p["page"], q): b
        for p in source["exams"]
        for q, b in zip(p["ids"], p["requests"], strict=True)
    }
    result = {}
    with zipfile.ZipFile(c.check(z, source["originals"][z.name])) as book:
        for lang in sorted({code for code, _, _ in wanted}):
            data = orjson.loads(
                book.read(f"MLQA_V1/test/test-context-{lang}-question-{lang}.json")
            )
            for article in data["data"]:
                for p in article["paragraphs"]:
                    page = p["context"]
                    sha = c.digest(page)
                    for qa in p["qas"]:
                        key = (lang, sha, qa["id"])
                        if key not in wanted:
                            continue
                        if c.digest(qa["question"]) != wanted[key] or key in result:
                            raise ValueError("Question address or multiplicity")
                        for ans in qa["answers"]:
                            t = ans["text"]
                            i = ans["answer_start"]
                            if (
                                i >= 0
                                and page.startswith(t, i)
                                and re.search(r"[^\W_]", norm(t).casefold())
                            ):
                                result[key] = t
                                break
    if result.keys() != wanted.keys() or len(wanted) != 2 * len(source["exams"]):
        raise ValueError("Missing original reference")
    return result


def derive(answer, target):
    s = answer["text"]
    good = s is not None and answer["stop"] in {"close", "stop"}
    return dict(
        valid=good, literal=good and s == target, exact=good and norm(s) == norm(target)
    )


def vectors(photo, typed, exchange):
    def sums(x):
        return np.asarray(x, dtype=np.int8).reshape(-1, 2).sum(axis=1)

    a, b, d = map(sums, (photo, typed, exchange))
    return dict(photo=(a == 2), typed=(b == 2), primary=((a == 2) & (d == 0)))


def verify(source, gold, proof, meta, service):
    arms = meta.keys()
    key = "answers" if service else "arms"
    path = "individual.jsonl.gz" if service else "grades.jsonl.gz"
    grades = list(c.consume(E / path, proof["rows"]))
    expected = [
        (p, q)
        for p in source["exams"]
        if not service or p["lang"] in ("en", "zh")
        for q in p["ids"]
    ]
    if len(expected) != len(grades):
        raise ValueError("Wrong number of questions")
    totals = 0
    for arm in arms:
        root = W / ("serving" if service else "replies") / arm
        views = (
            ("photo",) if arm.startswith("silent-") else ("photo", "typed", "exchanged")
        )
        if arm == "public" and not service:
            views += ("text", "instructed")
        remain = {(i, v) for i in range(len(grades)) for v in views}
        f = "answers.jsonl.gz"
        for row in c.consume(root / f, meta[arm]["files"][f]):
            i, v = row["row"], row["view"]
            remain.remove((i, v))
            p, q = expected[i]
            t = gold[p["lang"], p["page"], q]
            claim = grades[i][key][arm][v]
            for item in (grades[i], row):
                if (item["lang"], item["id"], item["key"], item["row"]) != (
                    p["lang"],
                    q,
                    p["key"],
                    i,
                ):
                    raise ValueError("Different positions")
            scores = derive(row["record"], t)
            if any(claim[k] != u for k, u in scores.items()):
                raise ValueError("Different returned wording or stop")
            totals += 1
        if remain:
            raise ValueError("Missing answer")
    rng = np.random.default_rng(1200393)
    scores = {}
    avg = {}
    n_intervals = 0
    for lang in ("en", "zh") if service else ("en", "zh", "es", "de"):
        cases = [a[key] for a in grades if a["lang"] == lang]
        if not cases:
            continue
        n = len(cases) // 2
        votes = rng.integers(n, size=(10_000, n))
        flags = {}
        single = {}
        out = scores[lang] = {}
        for a in arms:
            single[a] = {
                k: np.array([x[a][k]["exact"] for x in cases]) for k in cases[0][a]
            }
            flags[a] = {k: val.reshape(n, 2).all(1) for k, val in single[a].items()}
            result = proof["languages"][lang][a]
            out[a] = {}
            for v, z in flags[a].items():
                if (
                    int(z.sum()) != result[v]["both"]
                    or int(single[a][v].sum()) != result[v]["exact"]
                ):
                    raise ValueError("Wrong exact totals")
                out[a][v] = [int(single[a][v].sum()), int(z.sum())]
            if a.startswith("silent-"):
                continue
            flags[a].update(
                vectors(*(single[a][v] for v in ("photo", "typed", "exchanged")))
            )
            count = int(flags[a]["primary"].sum())
            if count != (result if service else result["exchange"])["primary"]:
                raise ValueError("Different answers after exchange")
            out[a]["primary"] = count
            x, y = single[a]["photo"], single[a]["typed"]
            out[a]["question_format"] = {
                "both": int((x & y).sum()),
                "photo_only": int((x & ~y).sum()),
                "typed_only": int((~x & y).sum()),
                "neither": int((~x & ~y).sum()),
            }
        for a in ("write", "follow"):
            if a not in flags:
                continue
            if service:
                tests = [(k, "public", k, k) for k in ("primary", "typed")]
            else:
                tests = [
                    (f"{a}-{b}/{k}", b, k, k)
                    for b in (["public"] if a == "write" else ["public", "write"])
                    for k in ("primary", "typed", "photo")
                ] + [
                    (a + "-mute/photo", "silent-" + a, "photo", "photo"),
                    (a + "-text/typed", "public", "typed", "text"),
                    (a + "-instruction/typed", "public", "typed", "instructed"),
                ]
            for name, b, v, u in tests:
                diff = flags[a][v].astype(int) - flags[b][u]
                estimates = np.r_[diff.mean(), diff[votes].sum(axis=1) / n]
                target = (proof["languages"] if service else proof["contrasts"])[lang][
                    name
                ]
                validate(estimates, target, diff)
                n_intervals += 1
                if lang in ("en", "zh") and (not service or name == "primary"):
                    avg[name] = avg.get(name, 0) + estimates / 2
    for name, draws in avg.items():
        validate(draws, proof["mean"] if service else proof["contrasts"]["mean"][name])
        n_intervals += 1
    return dict(responses=totals, intervals=n_intervals, languages=scores)


def validate(samples, record, diff=None):
    actual = np.r_[samples[0], np.percentile(samples[1:], (2.5, 97.5))]
    if not np.allclose(actual, [record["delta"], *record["ci"]], rtol=0, atol=1e-14):
        raise ArithmeticError("Interval mismatch")
    if diff is not None and (
        np.count_nonzero(diff > 0),
        np.count_nonzero(diff < 0),
    ) != (record["gains"], record["losses"]):
        raise ArithmeticError("Paired transition")


def main(freeze, result, individual):
    tick = start("verification")
    seal = c.read(E / "freeze.json", freeze)
    batch = c.read(E / "result.json", result)
    solo = c.read(E / "individual-result.json", individual)
    served = c.read(E / "individual.json", solo["individual"])
    if (
        batch["freeze"] != freeze
        or served["freeze"] != freeze
        or solo["selected"] != batch["decision"]["eligible"]
    ):
        raise ValueError("Unmatched stages")
    src = c.read(E / "sources.json", seal["sources"])
    inputs = {
        a: c.read(E / "replies" / (a + ".json"), pin)
        for a, pin in seal["responses"].items()
    }
    gold = originals(src)
    b = verify(src, gold, batch, inputs, False)
    s = verify(src, gold, solo, served["runs"], True) if solo["selected"] else None
    publish(
        "verification",
        dict(
            bindings=c.pins([R / "confirm.py"]),
            freeze=freeze,
            result=result,
            individual=individual,
            sources=seal["sources"],
            targets=len(gold),
            batch=b,
            single=s,
        ),
        tick,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
