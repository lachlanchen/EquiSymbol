"""Count both unpadded replies after replaying all of the returned mark streams."""

import sys
from collections import Counter

import numpy as np

from . import generate as g, grade, serve, project
from .study import R, W, E, LANGS, SEED, c, receipt, start, publish


def study(items, arm):
    """Derive the decision from the two primary languages alone."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.zeros(grade.DRAWS)
    mean = 0.0
    out = {}
    checks = {}
    for lang in LANGS[:2]:
        group = [x for x in items if x["lang"] == lang]
        n = len(group) // 2
        if not n or any(
            a["key"] != b["key"] for a, b in zip(group[::2], group[1::2], strict=True)
        ):
            raise ValueError("Missing article")
        flags = {}
        stats = out[lang] = {}
        for name in ("public", arm):
            sub = stats[name] = {"pages": n}
            hits = {}
            for v in serve.VIEWS:
                answers = [r["answers"][name][v] for r in group]
                x = np.array([r["exact"] for r in answers], dtype=int).reshape(n, 2)
                hits[v] = x.sum(1)
                sub[v] = dict(
                    grade.rollup(answers),
                    identical=sum(r["same"] for r in answers),
                    same_image=sum(r["same_image"] for r in answers),
                )
            main = (hits["photo"] == 2) & (hits["exchanged"] == 0)
            plain = hits["typed"] == 2
            sub["primary"] = int(main.sum())
            flags[name] = {"primary": main, "typed": plain}
        sample = rng.integers(n, size=(grade.DRAWS, n))
        for key in ("primary", "typed"):
            vector = flags[arm][key].astype(int) - flags["public"][key]
            boot = vector[sample].mean(1)
            stats[key] = dict(
                grade.interval(vector.mean(), boot),
                gains=int((vector > 0).sum()),
                losses=int((vector < 0).sum()),
            )
            if key == "primary":
                draws += boot * 0.5
                mean += vector.mean() * 0.5
                checks[lang] = bool(vector.sum() > 0)
            else:
                checks[lang + "_typed"] = bool(50 * vector.sum() >= -n)
    joint = grade.interval(mean, draws)
    checks["paired"] = joint["ci"][0] > 0
    return dict(languages=out, mean=joint, checks=checks, passed=all(checks.values()))


def grade_all(bank, info, a, seal):
    for label in ("public", a):
        serve.verify(bank, serve.OUTPUT / label, info["runs"][label], label)
    targets = grade.annotated(bank)
    result = {}
    for arm in ("public", a):
        prior = c.read(E / "replies" / (arm + ".json"), seal["responses"][arm])
        batch = {
            (x["row"], x["view"]): x
            for x in c.consume(
                W / "replies" / arm / g.FILES[0], prior["files"][g.FILES[0]]
            )
        }
        f = serve.OUTPUT / arm / "answers.jsonl.gz"
        for x in c.consume(f, info["runs"][arm]["files"][f.name]):
            i, v = x["row"], x["view"]
            base = batch[i, v]
            if (x["input_sha256"], x["id"]) != (base["input_sha256"], base["id"]):
                raise ValueError("Not the same question")
            row = result.setdefault(
                i, dict(row=i, key=x["key"], id=x["id"], lang=x["lang"], answers={})
            )
            row["answers"].setdefault(arm, {})[v] = dict(
                grade.grade(x["record"], *targets[i]),
                seconds=x["seconds"],
                same=x["record"] == base["record"],
                same_image=x["packet"] == base["packet"],
                same_raw=x["marks"] == base["marks"],
            )
    return [result[i] for i in sorted(result)]


def run(pin):
    tick = start("individual-result")
    info = receipt("individual", pin)
    a, weight, audit, seal = serve.selection(info["sight"], info["protocol"])
    if (
        info["selected"] != a
        or info["weight"] != weight
        or audit["freeze"] != info["freeze"]
    ):
        raise ValueError("Wrong installed update")
    out = dict(
        bindings=c.pins((R / "individual.py", R / "grade.py", R / "serve.py")),
        individual=pin,
        selected=a,
        released=None,
        passed=False,
    )
    if a is not None:
        bank = project.Bank(seal["projection"], "panel")
        rows = grade_all(bank, info, a, seal)
        if Counter(r["lang"] for r in rows) != {"en": 256, "zh": 164}:
            raise ValueError("Incomplete unpadded roster")
        out.update(study(rows, a), rows=c.rows(E / "individual.jsonl.gz", rows))
        if out["passed"]:
            out["released"] = a
    publish("individual-result", out, tick)
    print("Reader for browser validation", out["released"])


if __name__ == "__main__":
    run(*sys.argv[1:])
