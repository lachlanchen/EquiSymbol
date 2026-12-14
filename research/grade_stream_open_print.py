"""Rejoin held spellings and publisher artwork only after the complete output seal."""

from collections import Counter, defaultdict
from io import BytesIO
from time import perf_counter
import sys

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from rapidfuzz.distance import Levenshtein
from research import emit_stream_open_print as run
from research.emit_stream_inline import cpu, receipt
from research.grade_stream_inline import matches, clean_ink
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write

HERE = "research/grade_stream_open_print.py"
OUT = run.src.PUB / "result.json"
LEDGER = run.src.HOME / "scores.jsonl.gz"
PRINT = ("clean", "noisy")
ARMS = ("camera", "large", "scalar_unbroken", *run.CONDITIONS)
DRAWS = 10000


def membership(m):
    if not m.size:
        return set()
    a, b = linear_sum_assignment(m.astype(int), maximize=True)
    return {int(i) for i, j in zip(a, b, strict=True) if m[i, j]}


def pictures(im, original, items):
    # Empty optical crops count as false proposals.
    rects = [run.src.past.tight(im, r["box"]) if r["box"] is not None else None for r in items]
    boxes = [r if r is not None else [0, 0, 0, 0] for r in rects]
    ink = np.pad((im < 180).astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    hit = matches(original, boxes)
    clean = hit & clean_ink(ink, original, boxes)
    return dict(
        proposed=len(items),
        matched=sorted(membership(hit)),
        clean=sorted(membership(clean)),
        exact=bool(len(original) == len(boxes) and hit.diagonal().all()),
        in_order=bool(len(original) == len(boxes) and clean.diagonal().all()),
        empty=sum(r is None for r in rects),
    )


def grade(a, t, blob):
    if a["id"] != t["id"] or a["key"] != t["key"]:
        raise ValueError("Reordered page")
    page = dict(id=t["id"], group=t["group"], kind=t["kind"], pair=t["source_id"], n=len(t["text"]))
    book = t["kind"] not in PRINT
    if book:
        page["art"] = [r["bitmap"] for r in t["art"]]
        page["category"] = t["category"]
        with Image.open(BytesIO(blob)) as image:
            pix = np.asarray(image.convert("L"))
            assert all(
                b == run.src.past.tight(pix, a) for a, b in zip(t["boxes"], t["ink"], strict=True)
            )
    rows = {}
    for method in ARMS:
        r = a["projection"].get(method)
        v = a[method] if r is None else "".join("\ufffc" if x is None else x for x in r["spelling"])
        errors = Levenshtein.distance(t["text"], v)
        row = dict(edits=errors, exact=not errors, predicted=len(v))
        if r is not None:
            assert len(r["origins"]) == len(v)
            assert [i for i, x in enumerate(r["spelling"]) if x is None] == [
                k["position"] for k in r["marks"]
            ]
            row["pictures"] = len(r["marks"])
            if book:
                row["detection"] = pictures(pix, t["ink"], r["marks"])
        if book:
            row["ordinary_edits"] = Levenshtein.distance(
                t["text"].replace("\ufffc", ""), v.replace("\ufffc", "")
            )
            row["ordinary_exact"] = row["ordinary_edits"] == 0
            row["diplomatic_edits"] = Levenshtein.distance(t["diplomatic"], v)
        rows[method] = row
    page["arms"] = rows
    return page


def summary(group, book=False):
    total = sum(r["n"] for r in group)
    result = {}
    for arm in ARMS:
        a = [r["arms"][arm] for r in group]
        count = sum(r["edits"] for r in a)
        d = dict(errors=count, rate=count / total if total else None, perfect=sum(r["exact"] for r in a))
        if arm in run.CONDITIONS:
            d.update(held=sum(r["pictures"] for r in a), flagged=sum(r["pictures"] > 0 for r in a))
        if book:
            d.update(
                ordinary_edits=sum(r["ordinary_edits"] for r in a),
                ordinary_exact=sum(r["ordinary_exact"] for r in a),
                diplomatic_edits=sum(r["diplomatic_edits"] for r in a),
            )
        result[arm] = d
    return dict(pages=len(group), positions=total, by_arm=result)


def interval(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def difference(a, b, w, draws):
    est = a - b
    dist = est[draws].sum(1) / w[draws].sum(1)
    return dict(delta=float(est.sum() / w.sum()), ci=interval(dist))


def text_grade(rows):
    sets = {k: [i for i, r in enumerate(rows) if r["kind"] == k] for k in PRINT}
    primary = [rows[i] for i in sets["clean"]]
    assert primary and [r["pair"] for r in primary] == [rows[i]["pair"] for i in sets["noisy"]]
    assert len(primary) == len({r["pair"] for r in primary})
    sources = defaultdict(list)
    for i, r in enumerate(primary):
        sources[r["group"]].append(i)
    rng = np.random.Generator(np.random.PCG64(494313))
    draws = np.concatenate([rng.choice(v, (DRAWS, len(v))) for v in sources.values()], axis=1)
    answer = {}
    for tag, idx in sets.items():
        found = [rows[i] for i in idx]
        base = summary(found)
        base["by_collection"] = {k: summary([found[i] for i in subset]) for k, subset in sources.items()}
        counts = {arm: np.asarray([r["arms"][arm]["edits"] for r in found]) for arm in ARMS}
        w = np.asarray([r["n"] for r in found])
        contrasts = [("scalar", x) for x in ("large", "scalar_unbroken", "camera")] + [
            (x, "scalar") for x in ("hold", "detect", "union", "half", "strict")
        ]
        base["paired"] = {a + "-" + b: difference(counts[a], counts[b], w, draws) for a, b in contrasts}
        answer[tag] = base
    return answer


def group_marks(pairs, arm, frequencies):
    c = Counter()
    strata = defaultdict(Counter)
    for x, y in pairs:
        assert x["kind"] == "illustrated" and y["kind"] == "plain" and not y["art"]
        assert x["pair"] == y["pair"] and x["group"] == y["group"]
        a = x["arms"][arm]["detection"]
        b = y["arms"][arm]["detection"]
        n = len(x["art"])
        assert n > 0
        c.update(
            pairs=1,
            truth=n,
            matched=len(a["matched"]),
            clean=len(a["clean"]),
            predicted=a["proposed"] + b["proposed"],
            plain=b["proposed"],
            empty=a["empty"] + b["empty"],
            ordered=int(a["in_order"]),
            complete=int(a["in_order"] and b["proposed"] == 0),
            plain_pages=int(b["proposed"] > 0),
        )
        for i, (bitmap, category) in enumerate(zip(x["art"], x["category"], strict=True)):
            for label in (category, "repeated" if frequencies[bitmap] > 1 else "once"):
                strata[label].update(
                    sites=1, detected=int(i in a["matched"]), clean=int(i in a["clean"])
                )
    return dict(**c, strata=dict(strata))


def art_grade(rows, meta):
    ill = [r for r in rows if r["kind"] == "illustrated"]
    plain = [r for r in rows if r["kind"] == "plain"]
    groups = defaultdict(list)
    for x, y in zip(ill, plain, strict=True):
        groups[x["group"]].append((x, y))
    counts = Counter(art for r in ill for art in r["art"])
    n = len(groups)
    assert (
        n == meta["works"]
        and len(ill) == meta["pairs"]
        and len(counts) == meta["pictures"]
        and sum(counts.values()) == meta["sites"]
    )
    if not n:
        return dict(eligible=False)
    rng = np.random.Generator(np.random.PCG64(494314))
    draws = rng.integers(n, size=(DRAWS, n))
    outcome = {}
    variability = {}
    for arm in run.CONDITIONS:
        v = group_marks(list(zip(ill, plain, strict=True)), arm, counts)
        by_work = {u: group_marks(g, arm, counts) for u, g in groups.items()}

        def dist(k):
            return np.asarray([e[k] for e in by_work.values()])[draws].sum(1)

        denominator = dist("truth") + dist("predicted")
        full = v["truth"] + v["predicted"]
        variability[arm] = 2 * dist("clean") / denominator
        v.update(
            fp=v["predicted"] - v["matched"],
            missed=v["truth"] - v["matched"],
            f1=2 * v["matched"] / full,
            clean_f1=2 * v["clean"] / full,
            f1_interval=interval(2 * dist("matched") / denominator),
            clean_f1_interval=interval(variability[arm]),
            complete_interval=interval(dist("complete") / dist("pairs")),
            false_alarm_interval=interval(dist("plain_pages") / dist("pairs")),
            by_work=by_work,
        )
        outcome[arm] = v
    return dict(
        eligible=n >= 4 and sum(counts.values()) >= 32,
        works=n,
        illustrated=summary(ill, True),
        plain=summary(plain, True),
        detection=outcome,
        clean_paired={
            a + "-" + b: dict(
                delta=outcome[a]["clean_f1"] - outcome[b]["clean_f1"],
                ci=interval(variability[a] - variability[b]),
            )
            for a, b in [("detect", "hold"), ("union", "detect")]
        },
    )


def main(pin):
    cg = cpu()
    start = perf_counter()
    assert not OUT.exists()
    source = run.src.roster(run.SOURCE)
    run.authenticate(pin)
    records = load_rows(run.src.REFERENCE, source["reference"])
    rows = [grade(r, t, b) for (r, b), t in zip(run.rows(pin), records, strict=True)]
    assert len(rows) == len(source["images"])
    docs = text_grade(rows)
    art = art_grade(rows, source["cbeta"])
    decision = dict(scalar={k: docs[k]["paired"]["scalar-large"]["delta"] <= 0.01 for k in PRINT})
    for arm in ("detect", "union"):
        if art["eligible"]:
            v = art["detection"][arm]
            ok = v["clean_f1"] >= 0.85 and v["plain_pages"] * 10 <= v["pairs"]
            if arm == "union":
                ok &= v["clean_f1"] > art["detection"]["detect"]["clean_f1"]
        else:
            ok = False
        decision[arm] = ok
    h = save_rows(LEDGER, rows)
    write(
        OUT,
        dict(
            source=run.SOURCE,
            output=pin,
            program=sha(HERE),
            matcher=sha("research/grade_stream_inline.py"),
            draws=DRAWS,
            pages=len(rows),
            rows=h,
            documents=docs,
            cbeta=art,
            provisional_pending_recount=decision,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
