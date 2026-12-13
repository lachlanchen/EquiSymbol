"""Reconstruct the exact ink at each decision before scoring independently by family."""

from collections import defaultdict, Counter
import time
import sys
import numpy as np
import torch

from radial.stream_spot import WIDTH
from radial.stream_shelf import normalized
from research import grade_stream_spot as ref
from research import grade_stream_quotation as cited
from research.stream_boundary_panel import (
    PANEL,
    TRUTH,
    inputs,
    Q,
    SECTIONS,
    ENGLISH,
    STAGES,
    h,
    HOME,
    PUB,
    reader,
    read,
    write,
    sha,
)
from research.emit_stream_boundaries import (
    PROJECTION,
    FREEZE,
    settings,
    ARMS,
    FULL,
    prepared,
    restore_row,
)
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

SEED = 20270106
RESULT = PUB / "result.json"
SCORES = HOME / "evaluated.jsonl.gz"
PAIRS = {"referents": ("first", "last"), "word": ENGLISH, "quotation": Q}
COMPARISONS = {
    "spell": ("boundary", "spell"),
    "varied": ("boundary", "varied"),
    "conditioning": ("catalogue", "boundary"),
}


def close(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Joint external output pin required")
    cfg = read(FREEZE)
    x = cfg["settings"]
    assert x == settings(x["panel"], x["fit"]) and cfg["digest"] == h(str(sorted(x.items())))
    tasks = inputs(x["panel"])
    assert len(tasks) == len(cfg["files"]) == 1310
    for i, (r, mark) in enumerate(zip(tasks, cfg["files"], strict=True)):
        restore_row(i, r["tag"], cfg["digest"], mark)
    return cfg, tasks


def ranks(a, q, obs):
    proof = obs["boundaries"]
    candidates = proof["proposals"]
    raw, adjusted = (obs["results"][k] for k in ("boundary", "catalogue"))
    if q.question is not None:
        assert proof == dict(proposals=[], chosen=0, tried=0)
        assert all(raw[k] == adjusted[k] for k in ("call", "title", "literal", "found"))
        return
    fo = q.query.folio
    n = len(fo)
    assert len(candidates) == min(32, sum(min(WIDTH, n - i) for i in range(n)))
    last = None
    seen = set()
    valid = None
    for j, row in enumerate(candidates):
        s, e = row["begin"], row["end"]
        assert row["field"] == "question" and 0 <= s < e <= n and e - s <= WIDTH
        assert (s, e) not in seen
        seen.add((s, e))
        pos = (-row["score"], s, e)
        assert np.isfinite(pos[0]) and (last is None or pos > last)
        last = pos
        assert row["probability"] >= row["next_probability"] >= 0.0
        if j:
            assert candidates[j - 1]["next_probability"] == row["probability"]
        part = fo.take(range(s, e))
        assert row["pixels"] == part.fingerprint
        if valid is None:
            sel = ref.Span("question", s, e, part, row["probability"], row["next_probability"])
            word, _ = ref.reading(a.joint, sel, q.query)
            if word and a.model.shelf.lookup(word) is not None:
                valid = j
    assert proof["tried"] == (valid + 1 if valid is not None else len(candidates))
    assert proof["chosen"] == (valid or 0)
    for z, j in [(raw, 0), (adjusted, valid or 0)]:
        assert z["call"]["selected"] == {k: v for k, v in candidates[j].items() if k != "score"}


def answer_key(a, case, body, head, manifest, key):
    i = case["ordinal"]
    route = case["route"]
    assert h(head) == case["title"]
    p = a.model.shelf.lookup(head)
    if route in ("absent", "listed"):
        query = body["sentence"]
        assert query[case["start"] : case["start"] + len(head)] == head
        assert (p is not None) == (route == "listed")
    else:
        assert p and p.head == head
    if p:
        assert normalized(p.head) == normalized(head)
        if route != "last":
            assert p.group == case["group"]
    gold = None
    if route in FULL:
        m = manifest["illustrated"][i]
        g = key["art"][i]
        assert (
            g["targets"] == m["target_sha"] and [x["stage"] for x in g["items"]] == m["answer_classes"]
        )
        assert len(set(g["targets"])) == 2 and m["family"] == case["group"]
        v = body.get("question", body.get("sentence"))
        first, last = [STAGES[x][i % 2] for x in m["answer_classes"]]
        assert v.index(first) < v.index(last)
        if route == "drawing":
            assert case["image"] == m["rgba"]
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
    ranks(a, q, obs)
    orig, gold = answer_key(a, case, body, head, manifest, key)
    i = tag["ordinal"]
    route = tag["route"]
    scores = {}
    details = {}
    source = {}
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
        if route in Q:
            source[method] = a.joint.alphabet.spelling.render(doc.text().encode()) if doc else None
    item = dict(tag=tag, key=head, scores=scores, details=details, rank=obs["boundaries"]["chosen"])
    if route in Q:
        meta = manifest["quotations"][i]
        row = key["addresses"][i]
        refrow = key["spans"][i]
        j = Q.index(route)
        assert meta["family"] == case["group"] and row["questions"][j] == body["sentence"]
        pages = prepared(a, row, meta)
        target = cited.gold(a, pages, row, meta, refrow)
        for mode, part in obs["quotation"].items():
            view = "automatic" if mode in ARMS else mode
            data = source[mode] if mode in ARMS else pages[mode]
            expected = target[view][j]
            word = refrow["answers"][1 - j if view == "exchanged" else j]
            got = cited.candidate(a, "match", part, data)
            assessment = cited.score(got, expected, word, mode == "marked")
            scores.setdefault(mode, {}).update(
                {k: assessment[k] for k in ("exact", "pixels", "bytes", "text")}
            )
        item.update(collection=meta["group"], prompt=meta["questions"][j]["in_prompt"])
    return item


def compare(values):
    n = len(values)
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))
    summary = {}
    for metric in values[0]:
        x = {k: np.asarray([row[metric][k] for row in values], dtype=float) for k in values[0][metric]}
        assert all(np.isin(arr, [0.0, 0.5, 1.0]).all() for arr in x.values())
        contrasts = {}
        for name, (k, t) in COMPARISONS.items():
            d = x[k] - x[t]
            samples = d[draw].mean(axis=1)
            contrasts[name] = dict(
                gain=int((d > 0).sum()),
                loss=int((d < 0).sum()),
                delta=float(d.mean()),
                interval=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
        summary[metric] = dict(n=n, hits={k: float(v.sum()) for k, v in x.items()}, contrasts=contrasts)
    return summary


def transpose(row):
    result = defaultdict(dict)
    for method, labels in row["scores"].items():
        for f, v in labels.items():
            result[f][method] = v
    return dict(result)


def combine(records):
    grouped = defaultdict(list)
    for item in records:
        tag = item["tag"]
        grouped[tag["route"]].append(item)
    assert set(grouped) == set(SECTIONS)
    stats = {}
    for route in SECTIONS:
        rows = grouped[route]
        assert len({x["tag"]["group"] for x in rows}) == len(rows)
        part = {"all": rows}
        if route in FULL + Q:
            part.update({z: [x for x in rows if x["tag"]["language"] == z] for z in ("en", "zh")})
        stats[route] = {k: compare([transpose(r) for r in v]) for k, v in part.items()}
    for label, (x, y) in PAIRS.items():
        groups = defaultdict(list)
        for left, right in zip(grouped[x], grouped[y], strict=True):
            assert (
                left["tag"]["group"] == right["tag"]["group"]
                and left["tag"]["ordinal"] == right["tag"]["ordinal"]
            )
            a, b = transpose(left), transpose(right)
            both = {k: {m: a[k][m] and b[k][m] for m in a[k]} for k in a}
            if label == "word":
                both["fraction"] = {m: (int(a["title"][m]) + int(b["title"][m])) / 2 for m in ARMS}
            groups["all"].append(both)
            if label == "quotation":
                assert left["collection"] == right["collection"]
                groups[left["collection"]].append(both)
                if not left["prompt"] and not right["prompt"]:
                    groups["no_echo"].append(both)
        stats[label] = {k: compare(v) for k, v in groups.items()}
    return stats


def decide(stats):
    def low(route, key="title", contrast="spell"):
        return stats[route]["all"][key]["contrasts"][contrast]["interval"][0]

    def majority(lang):
        m = stats["direct"][lang]["main"]
        return m["hits"]["boundary"] > m["n"] / 2

    rate = stats["absent"]["all"]["returned"]["contrasts"]
    full = dict(
        improvement=low("word-en", "title", "varied") > 0,
        title_en=low("word-en") > -0.05,
        title_zh=low("word-zh") > -0.05,
        listed=low("listed") > -0.05,
        typed=low("direct", "main") > -0.05,
        drawing=low("drawing", "main") > -0.05,
        grounded=low("direct", "grounded") > -0.05,
        competing=low("referents") > -0.05,
        enough_en=majority("en"),
        enough_zh=majority("zh"),
        absent=rate["spell"]["delta"] <= 0.05,
        size=all(stats[k]["all"]["title"]["n"] >= 96 for k in SECTIONS),
    )
    pair = stats["quotation"]["all"]["exact"]
    n = pair["n"]
    extraction = dict(
        size=n >= 96,
        majority=pair["hits"]["boundary"] > n / 2,
        improvement=low("quotation", "exact", "varied") > 0,
        supplied=pair["hits"]["supplied"] >= 0.90 * n,
    )
    optional = dict(
        main=all(full.values()),
        further=low("word", "fraction", "conditioning") > 0,
        absent=rate["conditioning"]["delta"] <= 0.02,
    )
    return {
        k: dict(checks=g, passed=all(g.values()))
        for k, g in [("visual", full), ("quotation", extraction), ("conditioning", optional)]
    }


@torch.inference_mode()
def main(pin):
    t = time.perf_counter()
    root = cpu()
    assert not RESULT.exists() and not SCORES.exists()
    cfg, tasks = close(pin)
    manifest = read(PANEL)
    assert sha(TRUTH) == manifest["truth"]
    key = read(TRUTH)
    assert read(PROJECTION) == key["addresses"]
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
    decision = decide(stats)
    assert sha(FREEZE) == pin
    write(
        RESULT,
        dict(
            program=sha(__file__),
            freeze=pin,
            private=save_rows(SCORES, details),
            seed=SEED,
            selection=cfg["settings"]["panel"],
            summary=stats,
            decision=decision,
            chosen_rank=Counter(r["rank"] for r in details),
            cost=receipt(root, t),
        ),
    )
    for k, x in stats.items():
        print(
            k,
            [
                (m, y["hits"])
                for m, y in x["all"].items()
                if m in ("title", "main", "exact", "returned", "grounded")
            ],
        )
    print("result", sha(RESULT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
