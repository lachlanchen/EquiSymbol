"""Rejoin the original polygons by ID. Check counts, rectangles and photographed words independently."""

from collections import defaultdict
import math
import sys
import numpy as np
from research.visual_dialogue import common as c
from research.ink_prediction import assess
from . import study as s, source, result, fetch as f


def box_entry(src, notes, ref):
    if (
        src["question_id"] != ref["id"]
        or src["image_id"] != ref["image_id"]
        or src["answers"] != ref["answers"]
        or src["question"] != ref["question"]
    ):
        raise ValueError("Question changed")
    agreed = [source.text(t) for t in src["answers"]]
    maj = [k for k in set(agreed) if k and agreed.count(k) > 5]
    if maj != [ref["name"]]:
        raise ValueError("Ambiguous answer")
    words = notes[src["image_id"]]
    hits = [v for v in words if source.text(v["utf8_string"]) == maj[0]]
    if len(hits) != 1 or hits[0]["id"] != ref["word"]:
        raise ValueError("Ambiguous location")
    coords = np.array(hits[0]["points"]).reshape(-1, 2)
    ll = np.maximum(0, np.floor(coords.min(0)))
    hh = np.minimum(ref["size"], np.ceil(coords.max(0)))
    if list(np.concatenate((ll, hh))) != ref["box"]:
        raise ValueError("Polygon changed")
    if ref["narrow"] != (
        len(words) >= 5 and ref["name"] not in source.text(src["question"])
    ):
        raise ValueError("Changed text subset")


def verify_address(view, src):
    n = math.prod(src["grid"])
    for mode in ("distribution", "absolute"):
        x = (
            np.frombuffer(bytes.fromhex(view["logits"][mode]), "<f4")
            .reshape(n, 5)
            .astype(np.float64)
        )
        prob = np.exp(x[:, 0] - x[:, 0].max())
        h, w = src["grid"]
        val = x[:, 1:] - [0, 0, 2, 3]
        y = np.exp(-np.logaddexp(0.0, -val))
        y[:, 2:] = np.maximum(y[:, 2:], 1e-4)
        centres = (
            np.column_stack((np.arange(n) % w, np.arange(n) // w)) + y[:, :2]
        ) / [w, h]
        axes = np.clip(
            np.column_stack((centres - y[:, 2:] / 2, centres + y[:, 2:] / 2)), 0, 1
        )
        for method in (mode, ("peak" if mode == "distribution" else "absolute_peak")):
            if method == mode:
                edges = []
                for a in axes.T:
                    rank = np.argsort(a)
                    cdf = np.cumsum(prob[rank], dtype=np.longdouble)
                    edges.append(a[rank[(cdf >= cdf[-1] / 2).argmax()]])
            else:
                edges = axes[x[:, 0].argmax()]
            ends = np.array(edges) * np.tile(src["size"], 2)
            bounds = np.r_[np.floor(ends[:2]), np.ceil(ends[2:])]
            if bounds.tolist() != view["maps"][method]["box"]:
                raise ArithmeticError("Different quantile")


def raw(region, src):
    w, h = src["size"]
    if "mask" in region:
        rows, cols = src["grid"]
        idx = (np.arange(h) + 0.5) * rows / h
        jdx = (np.arange(w) + 0.5) * cols / w
        a = np.unpackbits(np.frombuffer(bytes.fromhex(region["mask"]), np.uint8))
        mask = a[idx.astype(int)[:, None] * cols + jdx.astype(int)]
        if c.digest(mask.tobytes()) != region["pixel"]:
            raise ValueError("Different cut")
        return mask.astype(bool)
    left, top, right, bottom = region["box"]
    a = np.zeros((h, w), bool)
    a[top:bottom, left:right] = True
    return a


def score(cut, row, exact):
    w, h = row["size"]
    target = np.zeros_like(cut)
    x, y, u, v = row["box"]
    target[y:v, x:u] = True
    union = np.count_nonzero(cut | target)
    common = np.count_nonzero(cut & target)
    returned = np.count_nonzero(cut)
    centre = False
    if returned:
        xx = np.sum(cut, axis=0) @ (np.arange(w) * 2 + 1)
        yy = np.sum(cut, axis=1) @ (np.arange(h) * 2 + 1)
        centre = bool(
            2 * x * returned <= xx < 2 * u * returned
            and 2 * y * returned <= yy < 2 * v * returned
        )
    return dict(
        hit=common * 2 >= union,
        iou=common / union,
        area=returned / cut.size,
        empty=returned == 0,
        recall=common / np.count_nonzero(target),
        centre=centre,
        joint=exact and 2 * common >= union,
    )


def verify(ref, item, stored, word_reader):
    if (
        stored["image"] != ref["rgb"]
        or stored["ordinal"] != ref["ordinal"]
        or stored["narrow"] != ref["narrow"]
    ):
        raise ValueError("Different label")
    for view, rq in item["views"].items():
        q = stored["views"][view]
        verify_address(rq, ref)
        ans = rq["record"]
        label = ans["text"]
        usable = bool(ans["stop"] in c.STOP and label and label.strip())
        exact = bool(usable and source.text(label) == ref["name"])
        n = (
            sum(word_reader(t) == word_reader(label) for t in ref["answers"])
            if usable
            else 0
        )
        if (
            q["exact"] != exact
            or q["finished"] != usable
            or abs(min(1.0, 0.3 * n) - q["credit"]) > 1e-9
        ):
            raise ValueError("Different spelling or termination")
        for mode, loc in rq["maps"].items():
            if score(raw(loc, ref), ref, exact) != q["spatial"][mode]:
                raise ValueError("Different physical score")


def rebuild(rows, summary, draws):
    rank = {}
    d = summary["comparisons"]
    names = list(d)
    vals = []
    for row in rows:
        ans = row["views"]["intact"]["spatial"]
        swapped = row["views"]["exchanged"]["spatial"]
        v = {}
        for m in s.MODELS:
            for k in ("hit", "joint", "iou"):
                v[f"{m}_{k}_vs_exchange"] = ans[m][k] - swapped[m][k]
                if m != "distribution":
                    v[f"{k}_vs_{m}"] = ans["distribution"][k] - ans[m][k]
        if set(v) != set(d):
            raise ValueError("Incomplete contrasts")
        vals.append([v[k] for k in names])
    ids = [rank.setdefault(r["image"], len(rank)) for r in rows]
    if (len(rows), len(rank)) != (summary["n"], summary["photos"]):
        raise ValueError("Group changed")
    for view in s.VIEWS:
        for m, stats in summary["views"][view]["scores"].items():
            part = [x["views"][view] for x in rows]
            values = [x["spatial"][m] for x in part]
            for k in result.FIELDS:
                if abs(sum(a[k] for a in values) / len(rows) - stats[k]) > 1e-10:
                    raise ArithmeticError("Different mean")
            if stats["found"] != sum(v["hit"] for v in values) or stats[
                "matched"
            ] != sum(v["joint"] for v in values):
                raise ArithmeticError("Different count")
            if (
                stats["spelling_only"]
                != sum(t["exact"] for t in part) - stats["matched"]
                or stats["region_only"] != stats["found"] - stats["matched"]
            ):
                raise ArithmeticError("Different exclusive count")
    return compare(ids, vals, names, d, draws)


def compare(ids, vals, names, expected, draws):
    x = np.array(vals, float)
    counts = np.bincount(ids)
    n = len(counts)
    mass = np.zeros((n, len(names)))
    np.add.at(mass, ids, x)
    rng = np.random.Generator(np.random.PCG64(1200436))
    out = []
    for j in range(0, draws, 40):
        cases = rng.integers(n, size=(min(draws - j, 40), n))
        out.append(mass[cases].sum(1) / counts[cases].sum(1)[:, None])
    lo, hi = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    error = 0.0
    for i, k in enumerate(names):
        v = expected[k]
        if (v["gains"], v["losses"]) != ((x[:, i] > 0).sum(), (x[:, i] < 0).sum()):
            raise ArithmeticError("Wrong sign")
        error = max(
            error,
            abs(hi[i] - v["high"]),
            abs(lo[i] - v["low"]),
            abs(x[:, i].mean() - v["delta"]),
        )
    if error > 1.0e-10:
        raise ArithmeticError("Different intervals")
    return float(error)


def matches(refs, items, expected, draws):
    keys = list(expected["statistics"])
    vec = []
    chosen = set()
    for j, b in enumerate(refs):
        if b["rgb"] in chosen:
            continue
        for i in range(j):
            a = refs[i]
            if (
                a["rgb"] == b["rgb"]
                and a["name"] != b["name"]
                and result.area(a["box"], b["box"]) == 0
            ):
                chosen.add(a["rgb"])
                row = {}
                for key in s.MODELS:
                    cuts = [
                        raw(items[k]["views"]["intact"]["maps"][key], refs[k])
                        for k in (i, j)
                    ]
                    own = int(
                        score(cuts[0], a, False)["hit"]
                        and score(cuts[1], b, False)["hit"]
                    )
                    other = int(
                        score(cuts[0], b, False)["hit"]
                        and score(cuts[1], a, False)["hit"]
                    )
                    row.update(
                        {
                            key + "_own": own,
                            key + "_other": other,
                            key + "_delta": own - other,
                        }
                    )
                vec.append([row[k] for k in keys])
                break
    if len(vec) != expected["n"]:
        raise ValueError("Pair count mismatch")
    return (
        compare(list(range(len(vec))), vec, keys, expected["statistics"], draws)
        if vec
        else 0.0
    )


def main(pin):
    start = s.start("recount")
    bound = s.bind(
        "recount", s.path("result"), s.R / "result.py", s.R / "emit.py", s.R / "seal.py"
    )
    scores = s.read("result", pin)
    refs, items = result.joined(scores["seal"])
    ledger = list(c.consume(s.W / result.LEDGER, scores["ledger"]))
    edition = source.roster(s.read("seal", scores["seal"])["source"])["edition"]
    f.sealed(edition, ["TextOCR_0.1_val.json", "TextVQA_0.5.1_val.json"])
    questions = source.read_questions("val")
    notes = defaultdict(list)
    for item in c.orjson.loads((f.DATA / "TextOCR_0.1_val.json").read_bytes())[
        "anns"
    ].values():
        if source.text(item["utf8_string"]) not in (".", ""):
            notes[item["image_id"]].append(item)
    scorer = assess.evaluator()
    for ref, item, stored in zip(refs, items, ledger, strict=True):
        box_entry(questions[ref["position"]], notes, ref)
        verify(ref, item, stored, scorer.answer_processor)
    if scores["draws"] != 10000:
        raise ValueError("Unexpected draws")
    worst = matches(refs, items, scores["pairs"], 10000)
    for name, group in scores["groups"].items():
        roster = [v for v in ledger if result.member(v, name)]
        if roster:
            worst = max(worst, rebuild(roster, group, 10000))
    if scores["decision"] != result.decision(scores["groups"]["all"]["comparisons"]):
        raise ValueError("Gate changed")
    s.release(
        "recount",
        start,
        bound,
        result=pin,
        passed=True,
        matched=len(ledger),
        regions=len(ledger) * 2 * len(s.MODELS),
        pairs=scores["pairs"]["n"],
        max_error=worst,
        decision=scores["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
