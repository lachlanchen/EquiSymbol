"""Recount from publisher addresses and actual responses with separate scalar rules."""

from collections import defaultdict
import re
import sys

import numpy as np

from research.visual_dialogue import common as c
from . import study as s


def expected(record):
    source = c.read(s.TRIAL, s.SOURCE)["data"]
    keep = {}
    titles = {}
    rows = list(c.consume(s.QUESTIONS, record["files"]["questions"]))
    for p in rows:
        i, j = p["publisher"]
        raw = source[i]["paragraphs"][j]
        assert p["passage"] == raw["context"]
        assert c.digest("volume-1261227\n" + raw["context"]) == p["id"]
        t = p["article"]
        titles[t] = source[i]["title"].rsplit("_", 1)[0]
        for index, q in enumerate(p["prompts"]):
            address = raw["qas"][q["k"]]
            assert (
                q["publisher"] == address["id"] and q["question"] == address["question"]
            )
            answers = set()
            for a in address["answers"]:
                text = re.sub(r"\s+", "", a["text"])
                pos = a["answer_start"]
                if (
                    0 < len(text) <= 128
                    and pos >= 0
                    and raw["context"].startswith(a["text"], pos)
                ):
                    answers.add(text)
            assert answers
            keep[t, index] = answers
    assert len(keep) == 2 * len(rows)
    return rows, titles, keep


def recount(sample, seal, report):
    queries, titles, answers = expected(sample)
    n = len(queries)
    labels = [
        "fixed_cells",
        "proportional",
        "grid_pair",
        "proportional_pair",
        "both_prints",
        "passage",
    ]
    sets = defaultdict(set)
    extra = defaultdict(lambda: defaultdict(int))
    unique = set()
    seconds = defaultdict(float)
    for r in c.consume(s.LEDGER, seal["ledger"]):
        m, t, q, f = r["mode"], r["article"], r["question"], r["layout"]
        assert r["id"] == queries[t]["id"] and r["edition"] == titles[t]
        source = queries[t]["prompts"][q]["hashes"][f]
        show = m if m.startswith("no_") else "normal"
        assert r["shown"] == source[show][int(not m.startswith("raw_"))]
        assert (m, t, q, f) not in unique
        unique.add((m, t, q, f))
        seconds[m] += r["seconds"]
        clean = re.sub(r"\s", "", r["answer"] or "")
        v = extra[m, f]
        eos = r["stop"] == "stop" or r["stop"] == "close"
        v["stopped"] += eos
        v["cap"] += int(not eos)
        v["large"] += int(r["size"] > 128)
        v["clear"] += r["clear"]
        v["steps"] += r["steps"]
        ok = clean in answers[t, q]
        v["fragment"] += int(
            bool(clean)
            and not ok
            and r["clear"]
            and any(a.find(clean) >= 0 for a in answers[t, q])
        )
        hit = ok and eos and r["size"] < 129 and r["clear"]
        v["exact"] += int(hit)
        if hit:
            sets[m, t, f].add(q)
    assert len(unique) == 28 * n == seal["records"]
    values = {}
    for name in s.ALL:
        per = []
        for i in range(n):
            a, b = sets[name, i, "fixed_cells"], sets[name, i, "proportional"]
            per.append(
                [
                    len(a),
                    len(b),
                    int(len(a) == 2),
                    int(len(b) == 2),
                    len(a & b),
                    int(len(a & b) == 2),
                ]
            )
        mtx = np.array(per, dtype=np.int32)
        values[name] = mtx
        for j, k in enumerate(labels):
            assert mtx[:, j].sum() == report["counts"][name][k]
            for work, totals in report["works"].items():
                group = [t for t in range(n) if titles[t] == work]
                assert (
                    totals["n"] == len(group) and mtx[group, j].sum() == totals[name][k]
                )
        for f in labels[:2]:
            assert extra[name, f] == report["counts"][name]["per_print"][f]
    pairs = report["paired"]
    assert len(pairs) == 8
    noise = 0
    rng = np.random.Generator(np.random.PCG64(1261227))
    indices = rng.choice(n, size=(10000, n), replace=True)
    intervals = 0
    for comment, fields in (pairs | dict(interaction=report["interaction"])).items():
        if comment == "interaction":
            d = (
                values["flow_plane"]
                + values["raw_original"]
                - values["flow_original"]
                - values["raw_plane"]
            )
        else:
            x, y = comment.split("-")
            d = values[x] - values[y]
        for j, k in enumerate(labels):
            signed = fields[k]
            count = n * (2 if j in [0, 1, 4] else 1)
            assert count == signed["n"]
            samples = d[:, j][indices].sum(axis=1) / count
            ci = np.quantile(samples, [0.025, 0.975])
            noise = max(
                noise,
                float(max(abs(ci - np.array(signed["ci"])))),
                abs(float(d[:, j].sum()) / count - signed["difference"]),
            )
            intervals += 1
            if comment != "interaction" and j in (0, 1, 4):

                def marks(key, u):
                    return (
                        sets[key, u, k]
                        if j < 2
                        else sets[key, u, "fixed_cells"] & sets[key, u, "proportional"]
                    )

                gain = sum(len(marks(x, i) - marks(y, i)) for i in range(n))
                loss = sum(len(marks(y, i) - marks(x, i)) for i in range(n))
            else:
                gain = sum(max(v, 0) for v in d[:, j])
                loss = sum(max(-v, 0) for v in d[:, j])
            assert (gain, loss) == (signed["positive"], signed["negative"])
    assert noise < 1e-12 and intervals == 54
    m = values["flow_plane"]
    clear = extra["flow_plane", "proportional"]["clear"]
    p = values["no_question"][:, :2].sum(0)
    q = values["no_passage"][:, :2].sum(0)

    def improvement(control):
        s0 = (m[:, 5] - values[control][:, 5])[indices].mean(1)
        return bool(np.quantile(s0, 0.025) > 0)

    qualify = bool(
        improvement("raw_plane")
        and m[:, 5].mean() >= 0.125
        and m[:, 3].mean() >= 0.25
        and m[:, 1].mean() / 2 >= 0.375
        and clear / (2 * n) >= 0.75
        and max(*p, *q) / (2 * n) <= 0.0625
        and (m[:, 1].sum() - max(p[1], q[1])) / (2 * n) >= 0.25
    )
    recommend = qualify and improvement("raw_original") and improvement("flow_original")
    assert (
        qualify == report["assessment"]["usable_transfer"]
        and recommend == report["assessment"]["recommend"]
    )
    return dict(
        passed=True,
        panels=n,
        decisions=len(unique),
        intervals=intervals,
        max_error=noise,
        language=qualify,
        recommend=recommend,
        answer_seconds=seconds,
    )


def main(pin):
    t = s.begin("recount")
    report = s.read("result", pin)
    closed = s.read("sealed", report["sealed"])
    sample = s.read("reserve", closed["reserve"])
    bind = report["bindings"] | s.bind(s.R / "recount.py", s.path("result"))
    s.publish("recount", t, bind, result=pin, **recount(sample, closed, report))


if __name__ == "__main__":
    main(*sys.argv[1:])
