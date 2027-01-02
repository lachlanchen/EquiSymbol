"""Join only the sealed image, input, packet, source-interval and reference records."""

from collections import defaultdict
import sys
import numpy as np

from research.coherent_reading import grade as earlier, emit as former
from research.reading_order import reserve as extra
from . import study as s, emit
from .study import c

DETAIL = "comparison.jsonl.gz"
PICK = "trained_page"
OLD = ("forced", "accepted")
N = 10_000
CODES = [
    s.R / "grade.py",
    s.R / "verify.py",
    *emit.CODE,
    s.camera.R / "grade.py",
    s.camera.R / "emit.py",
    s.xq.R / "reserve.py",
    "research/open_reading/grade.py",
    "research/open_reading/check.py",
]


def spelling(text, gold, lang):
    g = earlier.grade_of(
        {"result": {"text": text}}, gold, "en" if lang == "en" else "zh"
    )
    return int(g["exact"]), float(g["f1"])


def comparator(doc):
    scores = s.camera.read("score", s.IDENTITY["control_score"])
    source = s.camera.read("outputs", s.IDENTITY["control"])
    prior = list(s.camera.rows(source, former.LOG))
    check = list(s.camera.rows(scores, earlier.DETAIL))
    assert len(prior) == len(check) == former.TOTAL
    for item, q, old in zip(prior, earlier.scored(prior), check, strict=True):
        assert q == old and q["case"] == item["case"]
        yield q, item.get("result")
    assert doc["inputs"] == len(prior) + 96


def gold_of(case, gold):
    words, targets, posted, xquad = gold
    part = case["part"]
    if part == "support":
        row = targets[case["uid"]]
        assert all(row.get(k) == v for k, v in case.items() if k != "part")
        return bool(row["yes"]), row["gold"]
    if part == "xquad":
        return True, xquad[case["group"]][case["side"]]
    if part == "museum":
        return True, posted[case["id"], case["side"]]["answers"]
    return True, words[case["pid"], case["side"]]


def panel_id(case):
    if case["part"] == "museum":
        return "museum_wrong" if case["donor"] else "museum"
    if case["part"] == "traditional":
        return "traditional"
    if case["part"] == "xquad":
        return "xquad"
    return case["part"] + "_" + case.get("source", case["lang"])


def grade_line(a, gold, yes, lang, mode):
    if a is None:
        return dict(show=0, decline=0, unavailable=1, exact=0, f1=0.0, ok=0)
    if mode in OLD:
        show = mode == "forced" or a["accepted"]
        decline = not show
    else:
        show = a["status"] == "answer"
        decline = a["status"] == "declined"
    em, f = spelling(a["text"], gold, lang) if show and yes else (0, 0.0)
    return dict(
        show=int(show),
        decline=int(decline),
        unavailable=int(not (show or decline)),
        exact=em,
        f1=f,
        ok=em if yes else int(decline),
    )


def canonical(tape, marks):
    return "".join(tape.ink.names[k] if k >= 2 else "\ufffc" for k in marks)


def rows(doc):
    x = s.xq.read("reservation", s.IDENTITY["xquad"])
    xl = {r["group"]: r["en"]["answers"] for r in s.xq.rows(x, extra.REFERENCES)}
    assert len(xl) == 48
    gold = (*earlier.goal(), xl)
    base = list(comparator(doc))
    photos = s.read("camera", doc["camera"])
    tape = emit.course.tapes()
    for i, (line, (_, obs, _)) in enumerate(
        zip(s.rows(doc, emit.BOOK), emit.units(photos, tape), strict=True)
    ):
        obj = line["case"]
        lang = obj["lang"]
        part = obj["part"]
        name = panel_id(obj)
        yes, ref = gold_of(obj, gold)
        group = obj["id"] if part == "museum" else obj["group"]
        pair = (
            obj["group"]
            if part == "xquad"
            else obj["id"]
            if part == "museum"
            else obj["pair"]
            if part == "support"
            else obj["pid"]
        )
        stats = {}
        same = None
        if i < len(base):
            previous, raw = base[i]
            assert previous["case"] == obj and previous["yes"] == yes
            for mode in OLD:
                stats[mode] = grade_line(raw, ref, yes, lang, mode)
            assert previous["exact"] == stats["forced"]["exact"]
            assert previous["show"] == bool(stats["accepted"]["show"])
            if obs and raw:
                same = dict(
                    page=canonical(tape, obs.page) == raw["page"]["text"],
                    question=canonical(tape, obs.question) == raw["question"]["text"],
                )
        for mode in emit.CONDITIONS:
            stats[mode] = grade_line(line["arms"].get(mode), ref, yes, lang, mode)
        decision = line["arms"].get(PICK)
        old_same = None
        if i < len(base) and raw and decision and decision["interval"]:
            # Compare to the earlier model's chosen interval, not a gold interval.
            old_same = raw["bounds"] == decision["interval"]
        yield dict(
            index=i,
            panel=name,
            group=group,
            pair=pair,
            lang=lang,
            positive=yes,
            stats=stats,
            same_field=same,
            same_interval=old_same,
            missing=line["missing"],
            barriers=line.get("barriers"),
        )


def paired(data, methods):
    groups = list(dict.fromkeys(row["group"] for row in data))
    pos = {g: i for i, g in enumerate(groups)}
    marks = np.zeros((len(groups), 2, len(methods) + 1), dtype=np.int64)
    for e in data:
        v = marks[pos[e["group"]], int(e["positive"])]
        v[0] += 1
        v[1:] += [e["stats"][k]["ok"] for k in methods]
    side = marks[:, :, 0].sum(0) > 0
    g = len(groups)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    weights = rng.multinomial(g, np.full(g, 1 / g), size=N)
    sums = (weights @ marks.reshape(g, -1)).reshape(N, 2, -1)[:, side, :]
    assert (sums[:, :, 0] > 0).all()
    scores = np.mean(sums[:, :, 1:] / sums[:, :, :1], axis=1)
    q = marks.sum(0)[side]
    avg = (q[:, 1:] / q[:, :1]).mean(0)

    def item(x, points):
        lo, hi = np.quantile(points, [0.025, 0.975])
        return dict(mean=float(x), low=float(lo), high=float(hi))

    j = methods.index(PICK)
    result = {
        k: item(avg[j] - avg[i], scores[:, j] - scores[:, i])
        for i, k in enumerate(methods)
        if k != PICK
    }
    return result, item(avg[j], scores[:, j]), g


def outcomes(data, mode, allow):
    by_page = defaultdict(list)
    raw = [e["stats"][mode] for e in data]
    pos = sum(e["positive"] for e in data)
    neg = len(data) - pos
    for e, v in zip(data, raw, strict=True):
        by_page[e["pair"]].append(v["ok"])
    hits = sum(x["exact"] for x in raw)
    decline = sum(
        x["decline"] for x, e in zip(raw, data, strict=True) if not e["positive"]
    )
    value = (hits / pos + decline / neg) / 2 if neg else hits / pos
    if allow:
        assert all(len(g) == 2 for g in by_page.values())
    shown = sum(x["show"] for x in raw)
    return dict(
        exact=hits,
        refused=decline,
        refused_positive=sum(x["decline"] for x in raw) - decline,
        both=sum(all(g) for g in by_page.values()) if allow else None,
        balanced=value,
        positive_f1=sum(x["f1"] for x in raw) / pos,
        shown=shown,
        precision=hits / shown if shown else None,
        unavailable=sum(x["unavailable"] for x in raw),
        wrong=sum(
            x["show"] for x, e in zip(raw, data, strict=True) if not e["positive"]
        ),
    )


def report(data):
    groups = defaultdict(list)
    for x in data:
        groups[x["panel"]].append(x)
    panels = {}
    for name, pool in groups.items():
        methods = list(pool[0]["stats"])
        comparisons, ci, clusters = paired(pool, methods)
        success = {k: outcomes(pool, k, name != "support_external") for k in methods}
        assert abs(success[PICK]["balanced"] - ci["mean"]) < 1e-12
        fields = [x["same_field"] for x in pool if x["same_field"] is not None]
        cited = [x for x in pool if x["same_interval"] is not None]
        checks = dict(
            comparable=len(fields),
            same_page=sum(x["page"] for x in fields),
            same_question=sum(x["question"] for x in fields),
            cited=len(cited),
            same_address=sum(x["same_interval"] for x in cited),
            barriers=sum(
                bool(x["barriers"] and any(x["barriers"].values())) for x in pool
            ),
            missing=sum(bool(x["missing"]) for x in pool),
        )
        panels[name] = dict(
            n=len(pool),
            positive=sum(v["positive"] for v in pool),
            groups=clusters,
            outcomes=success,
            contrasts=comparisons,
            confidence=ci,
            readings=checks,
        )
    return panels


def decision(p):
    collections = ("support_en", "support_zh", "support_external")
    assert all(p[k]["n"] == 2 * p[k]["positive"] == 256 for k in collections)
    support = {
        k: p[k]["contrasts"]["accepted"]["low"] > 0
        and p[k]["outcomes"][PICK]["exact"] >= 64
        and p[k]["confidence"]["mean"] > 0.5
        for k in collections
    }
    natural = {
        k: (p[k]["outcomes"]["forced"]["exact"] - p[k]["outcomes"][PICK]["exact"])
        <= 0.03 * p[k]["n"]
        for k in ("upright_en", "upright_zh", "traditional", "tilted_en", "tilted_zh")
    }
    natural["museum"] = p["museum"]["outcomes"][PICK]["exact"] >= 38

    def bilingual(mode):
        return p["support_en"]["contrasts"][mode]["low"] > 0 and any(
            p[k]["contrasts"][mode]["low"] > 0 for k in collections[1:]
        )

    return dict(
        positive_training=bilingual("frozen_page"),
        positive_constraint=bilingual("trained_free"),
        support=support,
        other=natural,
        optional=all(support.values()),
        general=all(support.values()) and all(natural.values()),
    )


def main(pin):
    t, b = s.begin(
        "score",
        *CODES,
        c.check(s.path("verification"), pin),
        c.check(s.camera.path("score"), s.IDENTITY["control_score"]),
        c.check(s.camera.path("outputs"), s.IDENTITY["control"]),
        c.check(s.xq.path("reservation"), s.IDENTITY["xquad"]),
    )
    proof = s.read("verification", pin)
    doc = s.read("outputs", proof["outputs"])
    assert proof["attempts"] == doc["inputs"] == 1910
    s.file(doc, emit.FILES)
    records = list(rows(doc))
    assert len(records) == 1910
    p = report(records)
    action = decision(p)
    for k, v in p.items():
        print(k, v["n"], v["outcomes"][PICK], flush=True)
    files = {DETAIL: c.rows(s.W / DETAIL, records)}
    print(action, flush=True)
    s.finish(
        "score",
        t,
        b,
        verification=pin,
        outputs=proof["outputs"],
        camera=proof["camera"],
        fit=proof["fit"],
        inputs=len(records),
        files=files,
        panels=p,
        pick=PICK,
        decision=action,
        seed=s.SEED,
        draws=N,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
