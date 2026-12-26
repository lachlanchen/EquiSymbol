"""Reconstruct every answer, decision, fragment class and article interval from raw wires."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.visual_dialogue import common as c
from research.twin_print import pairs, draw
from research.printed_language import grade as prior
from . import study as s, grade, seal, project


def phase(y, z):
    if not y:
        return "empty"
    if y == z:
        return "right"
    if z[: len(y)] == y:
        return "prefix"
    if z[-len(y) :] == y:
        return "suffix"
    if z.find(y) >= 0:
        return "interior"
    if y.find(z) >= 0:
        return "long"
    return "other"


def bootstrap(values, report):
    assert len(values) == len(grade.MODES) * 384

    def matrix(name):
        groups = []
        for i in range(96):
            col = [
                [int(values[name, i, q, face]) for q in range(2)]
                for face in draw.LAYOUTS
            ]
            groups.append(
                [
                    sum(col[0]),
                    sum(col[1]),
                    sum(x * y for x, y in zip(*col)),
                    int(sum(map(sum, col)) == 4),
                ]
            )
        return np.array(groups)

    matrices = {k: matrix(k) for k in grade.MODES}
    for k, M in matrices.items():
        assert list(M.sum(0)) == [report["tally"][k][j] for j in grade.STAT]
    orders = (
        np.random.Generator(np.random.PCG64(1200485))
        .integers(0, 96, 960000)
        .reshape(-1, 96)
    )
    threshold = 0.0
    count = 0
    for pair, summary in report["effects"].items():
        a, b = pair.split("-")
        diff = matrices[a] - matrices[b]
        for i, key in enumerate(grade.STAT):
            n = 96 if i == 3 else 192
            effect = summary[key]
            expected = np.percentile(diff[:, i][orders].sum(axis=1) / n, [2.5, 97.5])
            threshold = max(threshold, float(max(abs(expected - effect["ci"]))))
            assert (
                n == effect["n"]
                and abs(effect["delta"] - float(diff[:, i].sum()) / n) < 1e-12
            )
            if i == 3:
                assert int((diff[:, i] == 1).sum()) == effect["gain"]
                assert int((diff[:, i] == -1).sum()) == effect["loss"]
            count += 1
    assert threshold <= 1e-12 and count == 36
    return count, threshold


def main(pin):
    tick = s.begin("recount")
    outcome = s.read("result", pin)
    meta, t = seal.read(outcome["sealed"], True)
    course = s.base.read("pairs", meta["course"])
    keys = {
        (p["id"], i): q["answer"]
        for p in c.consume(pairs.ANSWERS, course["files"][pairs.ANSWERS.name])
        for i, q in enumerate(p["answers"])
    }
    assert len(keys) == 192
    old = c.read(
        prior.s.PARENT
        / "artifacts"
        / next(iter(prior.project.SOURCES.values()))
        / "references.json",
        prior.KEYS,
    )
    pilot = {r["id"]: r["answer"] for r in old["reference_rows"] if r["kind"] == "qa"}
    _, catalogue = project.flow.restore(meta["earlier"])
    saved = [
        dict(r, mode="original", id=r["case"])
        for r in catalogue
        if r["arm"] == "original" and r["version"] == "flow"
    ]
    distances = {}
    flags = iter(c.consume(grade.LEDGER, outcome["ledger"]))
    values = {}
    domain = defaultdict(set)
    totals = Counter()
    effects = defaultdict(Counter)
    for r in t + saved:
        mode = r["mode"]
        face = r["layout"]
        ended = r["stop"] in c.STOP
        assert 0 < r["steps"] <= 128 and (ended or r["steps"] == 128)
        allowed = ended and r["size"] <= 128 and r["clear"]
        if r["panel"] == "reserved":
            gold = keys[r["id"], r["question"]]
        else:
            code = "_".join(r["id"].split("__")[1].split("_")[:3])
            gold = pilot[code]
        reply = "".join((r["answer"] or "").split())
        want = "".join(gold.split())
        ok = allowed and reply == want
        if r["panel"] == "pilot":
            k = (mode, face + "/" + r["condition"])
            if ok:
                domain[k].add(code)
            totals[k] += 1
            continue
        f = next(flags)
        assert f["packet"] == r["packet"] and f["exact"] == ok and f["mode"] == mode
        if mode == "initial":
            d = 0
            if r["clear"]:
                while not want.startswith(reply[: len(reply) - d]):
                    d += 1
            assert d == f["rewind"]
            distances[r["article"], r["question"], face] = d
        typ = phase(reply, want)
        assert f["phase"] == typ
        effects[mode, face][typ] += 1
        addr = mode, r["article"], r["question"], face
        assert addr not in values
        values[addr] = ok
    assert next(flags, None) is None and len(totals) == 36
    score = outcome["measures"]
    for (mode, layout), n in totals.items():
        assert n == 32
        q = outcome["pilot"][mode]["scores"][layout]
        C = domain[mode, layout]
        hist = {"qa_" + x for x in prior.PRIOR[layout.split("/")[0]]}
        assert len(C) == q["complete"] and len(C & hist) == q["previous"]
        assert len(C) - len({k[:-2] for k in C}) == q["paired"]
    for k, v in effects.items():
        assert dict(v) == score["phase"][k[0]][k[1]]["phases"]
    for d, bound in score["rewind"].items():
        blocked = {i for (i, j, f), x in distances.items() if x > int(d)}
        assert 96 - len(blocked) == bound["articles"]
        assert sum(x <= int(d) for x in distances.values()) == bound["question_prints"]
        assert (
            sum(
                all(values["own", i, j, f] for j in (0, 1) for f in draw.LAYOUTS)
                for i in blocked
            )
            == bound["successes_beyond"]
        )
    intervals, error = bootstrap(values, score)
    D = outcome["pilot"]["own"]["scores"]
    erasures = {
        f: max(
            len(domain["own", f + "/" + x + "_blank"]) for x in ("question", "passage")
        )
        for f in draw.LAYOUTS
    }
    props = D["proportional/normal"]
    passes = (
        props["complete"] >= 12
        and props["paired"] >= 4
        and props["readable"] >= 24
        and props["previous"] == 8
        and D["fixed_cells/normal"]["previous"] == 2
        and max(erasures.values()) <= 2
        and props["complete"] - erasures["proportional"] >= 8
        and D["book/normal"]["complete"] >= 4
    )
    assert passes == outcome["pilot"]["own"]["decision"]["passed"]
    article = all(
        score["effects"]["own-" + k]["article"]["ci"][0] > 0
        for k in ("initial", "alone", "exchanged", "original")
    )
    assert article == score["article_passed"] and outcome["eligible"] == (
        passes and article
    )
    result = outcome["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        tick,
        result,
        result=pin,
        passed=True,
        eligible=outcome["eligible"],
        verified=len(t),
        reserved=len(values),
        pilot=sum(totals.values()),
        intervals=intervals,
        max_error=error,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
