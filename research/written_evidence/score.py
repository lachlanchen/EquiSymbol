"""Physical alignment and exact written answers, scored on the same questions."""

from collections import Counter, defaultdict
from itertools import islice
import math
import re
import sys
from unicodedata import normalize

import numpy as np

from research.follow_ink import grade, project
from research.visual_quote import score as prior
from research.paper_view import study as paper, grade as margin
from .study import start, seal, E, W, R, ARMS, c, old, receipt
from . import close, emit

SEED = 1200400


def entity(t, money=False):
    text = "".join(normalize("NFKC", t or "").casefold().split())
    if money:
        text = re.sub(r"^(?:myr|rm)", "", text)
        text = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?:,|\.|$))", "", text)
    return text


def locate(record):
    w, h = (record["image_size"][k] for k in ("width", "height"))
    reasons = []
    boxes = []
    for key in paper.QUESTIONS:
        amount = key == "total"
        actual = entity((record.get("entities") or {}).get(key), amount)
        matches = {
            tuple(b)
            for b, t in zip(record["bboxes"], record["words"], strict=True)
            if actual and entity(t, amount) == actual
        }
        if len(matches) != 1:
            reasons.append(key + ("_multiple" if matches else "_absent"))
            continue
        x, y, r, b = box = matches.pop()
        if not 0 <= x < r <= w or not 0 <= y < b <= h:
            reasons.append(key + "_outside")
            continue
        boxes.append((box,))
    if len(boxes) == 2 and prior.capture(boxes[0], boxes[1][0])[0]:
        reasons.append("overlapping")
    return (boxes if not reasons else None), reasons


def exact(row, reference, clean):
    r = row["record"]
    return bool(
        r["valid"]
        and r["stop"] in c.STOP
        and clean(reference)
        and clean(r["text"]) == clean(reference)
    )


def measure(answer_boxes, rectangles, size, correct):
    trial = []
    for i, (target, box) in enumerate(zip(answer_boxes, rectangles, strict=True)):
        other = rectangles[1 - i]
        numerator, n = prior.capture(target, box or (0, 0, 0, 0))
        swapped, d = prior.capture(target, other or (0, 0, 0, 0))
        if n != d or d < 1:
            raise ValueError("Invalid coverage")
        ok = 2 * numerator >= n and numerator > swapped
        trial.append(
            dict(
                cover=numerator / n,
                other=swapped / n,
                delta=(numerator - swapped) / n,
                half=numerator * 2 >= n,
                full=numerator == n,
                hit=ok,
                exact=correct[i],
                joint=ok and correct[i],
                area=prior.area(box) / math.prod(size) if box else 0,
            )
        )
    return dict(
        fields=trial,
        located=all(q["hit"] for q in trial),
        exact=all(correct),
        joint=all(q["joint"] for q in trial),
    )


def evidence(pair, size, target, answers, place=None):
    guesses = {a: [(q["regions"][a] or {}).get("full") for q in pair] for a in ARMS}
    if place:
        guesses["place"] = place
    return {k: measure(target, v, size, answers) for k, v in guesses.items()}


def paragraph_rows(info):
    book, _, old_rows = close.old_answers()
    src = old.receipt("sources", old.receipt("fit", book["fit"])["sources"])
    outputs = iter(close.every(info))
    before = iter(old_rows)
    result = []
    codec = project.partner_bytes()
    for name, docs in emit.earlier.roster(old.receipt("fit", book["fit"])).items():
        labels = prior.labels(name, src)
        for doc, ref in zip(docs, labels, strict=True):
            pair = list(islice(outputs, 2))
            compared = list(islice(before, 2))
            if (
                len(pair) != 2
                or len(compared) != 2
                or any(q["key"] != doc["key"] or q["panel"] != name for q in pair)
            ):
                raise ValueError("Changed article pair")
            p = project.picture_page(doc, False)
            size = p.image.size
            target = [
                boxes for boxes, _ in prior.regions(p, doc, ref, pair[0]["grid"], codec)
            ]
            expressions = [doc["page"][slice(*addr[0])] for addr in ref["sites"]]
            correct = [
                exact(row, truth, grade.clean)
                for row, truth in zip(pair, expressions, strict=True)
            ]
            rects = [r["arms"]["place"]["box"] for r in compared]
            result.append(
                dict(
                    panel=name,
                    lang=doc["lang"],
                    key=doc["key"],
                    result=evidence(pair, size, target, correct, rects),
                )
            )
    if (
        next(outputs, None) is not None
        or next(before, None) is not None
        or len(result) != 439
    ):
        raise ArithmeticError("Review did not close")
    return result


def scan_key(source):
    return c.digest(str(source["key"]))


def receipt_text(pair, source):
    values = source.get("entities") or {}
    literal = [exact(r, values.get(r["id"]), paper.pair.clean) for r in pair]
    field = [
        exact(r, values.get(r["id"]), lambda t: entity(t, r["id"] == "total"))
        for r in pair
    ]
    return literal, field


def scan_rows(info, view, pairs):
    from research.paired_fields import sources
    import pyarrow.parquet as pq

    _, roster = margin.bind(view, pairs)
    training = {x["rgb"] for x in sources.sheets("train")}
    table = pq.ParquetFile(sources.download.corpus("test"))
    labels = table.read(
        columns=[
            "key",
            "image_size",
            "entities.date",
            "entities.total",
            "words",
            "bboxes",
        ],
        use_threads=False,
    ).to_pylist()
    if len(labels) != 361 or len(training) != 621:
        raise ValueError("Incomplete receipt source")
    rows = []
    out = iter(close.every(info))
    for scan in roster:
        pair = list(islice(out, 2))
        source = labels[scan["ordinal"]]
        size = [source["image_size"][k] for k in ("width", "height")]
        if (
            [r["id"] for r in pair] != list(paper.QUESTIONS)
            or scan_key(source) != scan["key"]
            or any(
                r["key"] != scan["key"]
                or any(x and x["size"] != size for x in r["regions"].values())
                for r in pair
            )
        ):
            raise ValueError("Unmatched scan or geometry")
        target, why = locate(source)
        overlap = scan["rgb"] in training
        correct, equivalent = receipt_text(pair, source)
        result = evidence(pair, size, target, correct) if target else None
        rows.append(
            dict(
                key=c.digest(scan["key"]),
                overlap=overlap,
                clean=bool(result and not overlap),
                why=why,
                exact=correct,
                equivalent=equivalent,
                result=result,
            )
        )
    if next(out, None) is not None or len(rows) != 358:
        raise ArithmeticError("Incomplete receipt grade")
    return rows


def difference(a, b, draw):
    d = np.array(a, dtype=float) - np.array(b, dtype=float)
    return dict(
        mean=float(d.mean()),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        ci=np.quantile(d[draw].mean(1), [0.025, 0.975]).tolist(),
    )


def report(rows):
    n = len(rows)
    if n == 0:
        return dict(pairs=0)
    scores = {}
    for k in rows[0]["result"]:
        pairs = [r["result"][k] for r in rows]
        pos = [q for r in pairs for q in r["fields"]]
        totals = {
            key: sum(p[key] for p in pairs) for key in ("located", "exact", "joint")
        }
        totals["questions"] = {
            key: sum(p[key] for p in pos)
            for key in ("half", "full", "hit", "exact", "joint")
        }
        totals["average"] = {
            key: math.fsum(p[key] for p in pos) / (2 * n)
            for key in ("cover", "other", "area")
        }
        totals["by_role"] = [
            {key: sum(p[key] for p in pos[j::2]) for key in ("hit", "exact", "joint")}
            for j in (0, 1)
        ]
        scores[k] = totals
    rng = np.random.Generator(np.random.PCG64(SEED))
    draw = rng.integers(0, n, size=(10000, n))
    delta = {}
    for k in scores:
        if k == "across":
            continue
        delta[k] = {
            m: difference(
                [r["result"]["across"][m] for r in rows],
                [r["result"][k][m] for r in rows],
                draw,
            )
            for m in ("located", "joint")
        }
    return dict(pairs=n, scores=scores, against=delta)


def decision(results, baseline, minimum):
    return bool(
        results["pairs"] >= minimum
        and 2 * results["scores"]["across"]["located"] > results["pairs"]
        and results["against"][baseline]["located"]["ci"][0] > 0
    )


def run(pin, pair_pin):
    tick = start("result")
    all_done = receipt("freeze", pin)
    paragraphs = receipt("paragraphs", all_done["paragraphs"])
    scans = receipt("scans", all_done["scans"])
    if scans["fit"] != paragraphs["fit"]:
        raise ValueError("Reader differs")
    # Recheck both native roster closures before joining either reference table.
    for p in (paragraphs, scans):
        if sum(1 for _ in close.every(p)) != emit.SIZES[p["phase"]]:
            raise ValueError("Unexpected ledger length")
    margin.bind(all_done["full_view"], pair_pin)
    measurements = paragraph_rows(paragraphs)
    forms = scan_rows(scans, all_done["full_view"], pair_pin)
    pages = defaultdict(list)
    for r in measurements:
        pages[(r["panel"], r["lang"])].append(r)
    by_lang = {
        name + "/" + lang: report(group) for (name, lang), group in pages.items()
    }
    for k, fixed in {
        "earlier/en": 39,
        "earlier/zh": 16,
        "earlier/es": 15,
        "earlier/de": 16,
        "further/en": 39,
        "further/es": 1,
        "further/de": 0,
    }.items():
        if by_lang[k]["scores"]["place"]["located"] != fixed:
            raise ArithmeticError("Prompt-only results changed")
    valid = [r for r in forms if r["result"]]
    clean = [r for r in valid if r["clean"]]
    form = dict(
        all_pairs=len(forms),
        excluded_reasons=Counter(w for r in forms for w in r["why"]),
        overlap=sum(r["overlap"] for r in forms),
        distinct=len(valid),
        eligible=len(clean),
        different_boxes=report(valid),
        without_overlap=report(clean),
        exact_both=sum(all(r["exact"]) for r in forms),
        each=[sum(r["exact"][i] for r in forms) for i in (0, 1)],
        entity_equivalent={
            name: dict(
                n=len(bucket),
                both=sum(all(r["equivalent"]) for r in bucket),
                each=[sum(r["equivalent"][i] for r in bucket) for i in (0, 1)],
                joint={
                    arm: sum(
                        all(row["equivalent"]) and row["result"][arm]["located"]
                        for row in bucket
                    )
                    for arm in ARMS
                }
                if name != "all"
                else None,
            )
            for name, bucket in (("all", forms), ("distinct", valid), ("clean", clean))
        },
    )
    essential = ["earlier/en", "further/en"]
    verified = all_done["passed"]
    outcome = dict(
        paragraphs=verified
        and all(decision(by_lang[k], "place", 1) for k in essential),
        scans=verified and decision(form["without_overlap"], "before", 64),
        verified=verified,
    )
    hashes = {
        k: c.rows(W / (k + "-score.jsonl.gz"), v)
        for k, v in (("paragraphs", measurements), ("scans", forms))
    }
    seal(
        "result",
        tick,
        [
            E / "freeze.json",
            paper.pair.E / "freeze.json",
            R / "score.py",
            E / "addressing.md",
            R / "close.py",
            old.R / "score.py",
            paper.R / "grade.py",
            paper.pair.R / "closure.py",
        ],
        freeze=pin,
        paired=pair_pin,
        paragraphs=by_lang,
        scans=form,
        decision=outcome,
        rows=hashes,
    )
    print(outcome, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
