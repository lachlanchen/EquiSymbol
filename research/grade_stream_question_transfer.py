"""Close all five readers before recovering titles, photographs and pronunciation labels."""

from __future__ import annotations
import numpy as np
from collections import defaultdict
import sys
import time

from radial.stream_shelf import normalized
from research import grade_stream_spot as ref
from research.stream_question_transfer import (
    TRUTH,
    PANEL,
    inputs,
    STAGES,
    h,
    HOME,
    PUB,
    reader,
    read,
    write,
    sha,
)
from research.emit_stream_question_transfer import FREEZE, settings, ARMS, FULL, restore_row
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

SEED = 20270107
RESULT = PUB / "result.json"
SCORES = HOME / "evaluated.jsonl.gz"
OBJECTS = ("title", "entry", "returned")
EXPOSURE = "ca14f1fd783b271efe55c5585b50a0ca9ffcce09e6571210cbc3600592675940"


def close(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Joint external output pin required")
    cfg = read(FREEZE)
    x = cfg["settings"]
    assert x == settings(x["panel"], x["fit"]) and cfg["digest"] == h(str(sorted(x.items())))
    tasks = inputs(x["panel"])
    assert len(tasks) == len(cfg["files"]) == 1650
    for i, (r, mark) in enumerate(zip(tasks, cfg["files"], strict=True)):
        restore_row(i, r["tag"], cfg["digest"], mark)
    return cfg, tasks


def answer_key(a, case, body, head, manifest, key):
    assert h(head) == case["title"]
    p = a.model.shelf.lookup(head)
    kind = case["route"]
    if kind in ("listed", "absent", "dureader"):
        query = body["sentence"]
        assert query[case["start"] : case["start"] + len(head)] == head
        assert bool(p) == case.get("listed", kind == "listed")
    else:
        assert p and p.head == head
    if p:
        assert normalized(p.head) == normalized(head) and p.group == case["group"]
    if kind not in FULL:
        return p, None
    i = case["ordinal"]
    m, g = manifest["art"][i], key["art"][i]
    assert m["family"] == case["group"] and g["targets"] == m["targets"]
    assert len(set(m["targets"])) == 2 and [x["stage"] for x in g["items"]] == m["stages"]
    s = body.get("question", body.get("sentence"))
    lang = int(case["language"] == "zh")
    a1, a2 = [STAGES[x][lang] for x in m["stages"]]
    assert s.index(a1) < s.index(a2)
    if kind == "drawing":
        assert case["image"] == m["source"]
    gold = ref.get_page(
        a, dict(id=m["id"], group=m["family"], reverse=False), dict(id=m["id"], head=head), g
    )
    return p, gold


def grade(a, obs, body, case, head, manifest, key):
    tag = obs["tag"]
    q = ref.intake(a, tag, body)
    assert ref.same_json(obs["source"], ref.capture(q))
    visuals = [q.query.folio] + ([q.seen.folio] if q.question else [])
    for packet, raster in zip(obs["streams"], visuals, strict=True):
        ref.reopen(a.joint, packet, raster)
    orig, gold = answer_key(a, case, body, head, manifest, key)
    route = tag["route"]
    scores = {}
    details = {}
    for method, z in obs["results"].items():
        literal, mode, doc = ref.consult(a, "spell" if method == "spell" else "ink", q, z)
        marks = dict(
            title=literal == head,
            entry=bool(doc and orig and doc.head == orig.head),
            returned=doc is not None,
        )
        if route in FULL:
            y = obs["results"][z["reuse"]] if "reuse" in z else z
            physical = ref.reply(a, q, doc, y["reply"])
            extended = ref.earned(literal, doc, physical, *gold, a.joint.alphabet.words)
            assert marks["title"] == extended["title"] and marks["entry"] == extended["entry"]
            marks.update({f: bool(extended[f]) for f in ref.METRICS})
        scores[method] = marks
        details[method] = dict(
            reading=mode,
            literal=literal,
            found=z["found"],
            reuse=z.get("reuse"),
            over=bool(literal and head in literal and literal != head),
            under=bool(literal and literal in head and literal != head),
        )

    return dict(
        tag=tag,
        cohort=case.get("cohort"),
        key=head,
        scores=scores,
        details=details,
        pair=case.get("pair"),
        cost=obs["cost"],
        responses=sum("reply" in a for a in obs["results"].values()),
    )


def comparison(rows, paired=False):
    n = len(rows)
    unit = 2 if paired else 1
    if paired:
        for j in range(0, n, 2):
            assert rows[j]["pair"] == rows[j + 1]["pair"] == j // 2
    m = n // unit
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(m, size=(10000, m))
    metrics = {}
    for key in rows[0]["scores"]["student"]:
        y = {k: np.array([int(a["scores"][k][key]) for a in rows]) for k in ARMS}
        contrasts = {}
        for k in ARMS[:-1]:
            d = y["student"] - y[k]
            samples = d.reshape(m, unit).mean(axis=1)[draw].mean(axis=1)
            contrasts[k] = dict(
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                delta=float(d.mean()),
                interval=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
        metrics[key] = dict(
            n=n, units=m, hits={k: int(v.sum()) for k, v in y.items()}, student_minus=contrasts
        )
    return metrics


def joined(a, b, keys):
    assert len(a) == len(b)
    out = []
    for lft, rgt in zip(a, b, strict=True):
        assert lft["tag"]["ordinal"] == rgt["tag"]["ordinal"]
        out.append(
            dict(
                scores={
                    k: {v: bool(lft["scores"][k][v] and rgt["scores"][k][v]) for v in keys} for k in ARMS
                },
                pair=rgt.get("pair"),
            )
        )
    return out


def combine(rows):
    sets = defaultdict(list)
    for item in rows:
        r = item["tag"]["route"]
        sets[r].append(item)
        if r in ("direct-zh", "direct-en"):
            sets[r + "/" + item["cohort"]].append(item)
    summaries = {}
    for name, items in sets.items():
        assert len({item["tag"]["group"] for item in items}) == len(items)
        summaries[name] = comparison(items, name in ("first", "last", "substitute"))
    zh = sets["direct-zh/typed"]
    changes = sets["substitute"]
    for i, (a, b) in enumerate(zip(zh, changes, strict=True)):
        assert a["key"] == changes[i ^ 1]["key"] and a["key"] != b["key"]
    summaries["subject_change"] = comparison(joined(zh, changes, OBJECTS), True)
    summaries["competition"] = comparison(joined(sets["first"], sets["last"], OBJECTS), True)
    summaries["both_origins"] = comparison(joined(sets["word-en"], sets["word-zh"], OBJECTS))
    summaries["both_languages"] = comparison(joined(sets["direct-zh"], sets["direct-en"], ref.METRICS))
    return summaries


def decision(s):
    def above(route, metric, control="spell", v=-0.05):
        return s[route][metric]["student_minus"][control]["interval"][0] > v

    def hit(route, metric):
        x = s[route][metric]
        return x["hits"]["student"] / x["n"]

    gates = dict(
        families=s["direct-zh"]["main"]["n"] >= 160,
        majority_zh=hit("direct-zh", "main") > 0.5,
        majority_en=hit("direct-en", "main") > 0.5,
        chinese_vs_spell=above("direct-zh", "main", "spell", 0),
        chinese_vs_matched=above("direct-zh", "main", "matched", 0),
        english=above("direct-en", "main"),
        evidence=above("direct-zh", "grounded"),
        listed=above("listed", "title"),
        origins_en=above("word-en", "title"),
        origins_zh=above("word-zh", "title"),
        pictures=s["drawing"]["main"]["n"] < 96 or above("drawing", "main"),
        unlisted=s["absent"]["returned"]["student_minus"]["spell"]["delta"] <= 0.05,
        competition=hit("competition", "title") >= 0.90,
        subject_change=hit("subject_change", "title") >= 0.90,
    )
    return dict(
        gates=gates, accept=all(gates.values()), default="student" if all(gates.values()) else "spell"
    )


def main(pin):
    t = time.perf_counter()
    root = cpu()
    assert not RESULT.exists() and not SCORES.exists()
    cfg, tasks = close(pin)
    manifest = read(PANEL)
    assert sha(TRUTH) == manifest["truth"]
    key = read(TRUTH)
    a, _ = ref.Model.load(ref.DEPLOY, device="cpu", expected=cfg["settings"]["writer"]["parent"]["card"])
    details = []
    fit = a.model.shelf
    try:
        with reader("test", pictures=False) as test:
            shelves = dict(fit=fit, test=test)
            assert {k: s.identity for k, s in shelves.items()} == cfg["settings"]["indices"]
            for i, (request, meta, head, stamp) in enumerate(
                zip(tasks, manifest["cases"], key["words"], cfg["files"], strict=True)
            ):
                a.model.shelf = shelves[meta["index"]]
                obs = restore_row(i, request["tag"], cfg["digest"], stamp)
                details.append(grade(a, obs, request["body"], meta, head, manifest, key))
                if (i + 1) % 100 == 0 or i in (0, 128, 256, 542, 798, 799):
                    print("read", i + 1, round(time.perf_counter() - t, 2), flush=True)
    finally:
        a.model.shelf = fit
        a.close()

    stats = combine(details)
    verdict = decision(stats)
    assert sha(FREEZE) == pin and sha(PUB / "exposure.json") == EXPOSURE
    write(
        RESULT,
        dict(
            program=sha(__file__),
            freeze=pin,
            subjects=sha(PANEL),
            exposure=EXPOSURE,
            stats=stats,
            selection=verdict,
            scores=save_rows(SCORES, details),
            total=len(details),
            writer_calls=sum(v["responses"] for v in details),
            owner=cfg["owner"],
            bootstrap=dict(seed=SEED, n=10000),
            author_cost=cfg["cost"],
            selector_seconds={k: sum(v["cost"][k] for v in details) for k in ARMS},
            checks=receipt(root, t),
        ),
    )
    for key, x in stats.items():
        metric = "main" if "main" in x else "title"
        print(key, metric, x[metric]["hits"])
    print("receipt", sha(RESULT), verdict)


if __name__ == "__main__":
    main(sys.argv[1])
