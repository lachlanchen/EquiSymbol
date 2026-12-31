"""Recount answer and evidence events from the publisher records and source ink.

This verification runs only after both presentations and the original scores
are closed. It neither loads the reader nor changes any returned rectangle.
"""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from pathlib import Path
import os
import re
import string
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from research.answer_transfer import printer
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

from . import data, emit, paper, score, seal

SCRIPT = Path(__file__)
PLAN = "9a8638dbf194d862fb64d8db0c986097922eeab9ea3adbabdba12a476ef58940"
PINS = "17ecf063ad6cab330c9230294d955a9f16fabeb6918ad39842a2349318b631dd 2716b5f13b17a0bf8adf40fb2d9cd480dc779e2b743ef667100089326487cf0d 9d359e506cf477b59ce9fd7fdc4a497157024f4bd74ea67fb816aabf4a432133 831ad9ae0c06683a4a2e15aceaa83c9f3613ade11646eff30ab2d49052a593a0 9ac60d012d08a0b7035654ac6e855af4348670c867c86477509d8a8831fff817".split()
OUT = data.PUB / "addresses.json"
LEDGER = data.PRIVATE / "locations.jsonl.gz"
DRAWS, SEED = 10000, 603004
KEYS = ("exact", "original", "located", "support", "pair", "joint", "grounded")
MODES = ("linked", "individual", "coverage", "all", "erased")


def normal(s):
    no_marks = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(the|a|an)\b", " ", no_marks).split())


def answers(hypothesis, reference):
    if hypothesis is None:
        return 0, 0.0
    x, y = map(normal, (hypothesis, reference))
    hit = int(x == y)
    if not hit and any(t in ("yes", "no", "noanswer") for t in (x, y)):
        return 0, 0.0
    pred, gold = Counter(x.split()), Counter(y.split())
    overlap = sum(min(count, gold[t]) for t, count in pred.items())
    return hit, 2 * overlap / (
        sum(pred.values()) + sum(gold.values())
    ) if overlap else 0.0


def combine(title, parts):
    text = "".join(parts)
    prefix = title + " " * bool(title and text)
    span = []
    pos = len(prefix)
    for sentence in parts:
        span.append((pos, pos + len(sentence)))
        pos += len(sentence)
    return prefix + text, span


def reference(row):
    names = row["context"]["title"]
    content = row["context"]["sentences"]
    facts = row["supporting_facts"]
    supports = set(facts["title"])
    pair = None
    if len(supports) == 2 and all(names.count(n) == 1 for n in supports):
        pair = sorted(names.index(n) for n in supports)
    ranges = [combine(t, b) for t, b in zip(names, content, strict=True)]
    sentences = set()
    bad = 0
    for name, number in zip(facts["title"], facts["sent_id"], strict=True):
        if names.count(name) != 1:
            bad += 1
            continue
        k = names.index(name)
        ids = ranges[k][1]
        if not isinstance(number, int) or number < 0 or number >= len(ids):
            bad += 1
            continue
        sentences.add((k, *ids[number]))
    return pair, sentences, bad, [x[0] for x in ranges]


def geometry(press, title, parts, page):
    """Reconstruct the exact compositor, including the gap at the title break."""
    body = "".join(parts)
    with Image.open(BytesIO(page)) as picture:
        assert picture.mode == "L"
        original = np.array(picture)
    canvas = np.zeros_like(original)
    blocks = [list(press.lines(t)) for t in (title, body)]
    assert canvas.shape == (
        2 * printer.MARGIN + printer.GAP * sum(map(len, blocks)),
        printer.WIDTH + 2 * printer.MARGIN,
    )
    positions = {}
    n = 0
    row = 0
    for k, block in enumerate(blocks):
        assert "".join(block) == (title, body)[k]
        if k and title and body:
            n += 1
        for line in block:
            x = float(printer.MARGIN)
            for ch in line:
                stamp = press.stamp(ch)
                paint = stamp.paint
                left = round(x) + stamp.offset[0]
                top = (
                    printer.MARGIN + row * printer.GAP + printer.BASE + stamp.offset[1]
                )
                h, w = paint.shape
                box = canvas[top : top + h, left : left + w]
                assert left >= 0 and top >= 0 and box.shape == paint.shape
                np.maximum(paint, box, out=box)
                if not ch.isspace() and np.any(paint):
                    positions[n] = (left, top, paint)
                n += 1
                x += stamp.advance
            row += 1
    assert n == len(combine(title, parts)[0])
    assert np.array_equal(canvas, 255 - original), "Source page has changed"
    return canvas.shape, positions


def contiguous(positions, taken):
    if not taken:
        return None
    lo, hi = min(taken), max(taken) + 1
    return (lo, hi) if all(i in taken for i in positions if lo <= i < hi) else None


def print_span(layout, rectangles):
    shape, positions = layout
    mask = np.zeros(shape, dtype=bool)
    for rec in rectangles:
        if rec is None:
            continue
        x, y, u, v = rec
        assert 0 <= x < u <= shape[1] and 0 <= y < v <= shape[0]
        mask[y:v, x:u] = True
    got = set()
    for i, (x, y, paint) in positions.items():
        h, w = paint.shape
        selected = mask[y : y + h, x : x + w]
        if selected.any() and 2 * int(paint[selected].sum()) >= int(paint.sum()):
            got.add(i)
    return contiguous(positions, got)


def digital_span(text, a, b):
    assert 0 <= a < b <= len(text)
    ink = [i for i in range(a, b) if not text[i].isspace()]
    return (ink[0], ink[-1] + 1) if ink else None


def assign(record, answer, bank, pair, facts, layout, method):
    a = record["address"]
    exact, f1 = answers(record["text"], answer)
    interval = None
    picked = record["chosen"]
    raw = located = support = cited = 0
    if a is not None:
        k = a["article"]
        assert k in picked
        text = bank[k]
        interval = (
            print_span(layout[k], record["boxes"])
            if layout is not None
            else digital_span(text, a["start"], a["stop"])
        )
        if interval:
            lo, hi = interval
            assert 0 <= lo < hi <= len(text)
            raw = int(bool(normal(answer)) and normal(text[lo:hi]) == normal(answer))
            located = exact * raw
            cited = int(
                any(j == k and start <= lo and hi <= end for j, start, end in facts)
            )
            support = located * cited
    item = dict(
        exact=exact,
        f1=f1,
        original=raw,
        located=located,
        support=support,
        visible=int(bool(interval)),
        cited=cited,
        article=None if a is None else a["article"],
        extent=interval,
    )
    if method != "all":
        assert len(picked) == 2 and len(set(picked)) == 2
        ok = int(pair == sorted(picked))
        item.update(
            pair=ok,
            joint=ok * exact,
            grounded=ok * support,
            recall=len(set(pair or []).intersection(picked)) / 2,
        )
    return item


def compare(item, prior):
    for name in ("exact", "f1", "joint", "recall"):
        if name in prior:
            assert prior[name] == item[name]
    if "correct_pair" in prior:
        assert prior["correct_pair"] == item["pair"]


def record(row, doc, prior, pred, press=None, pictures=None):
    assert doc["id"] == prior["id"] == pred["id"] == row["id"]
    pairs = list(zip(row["context"]["title"], row["context"]["sentences"], strict=True))
    assert (
        doc["source"]
        == pred["source"]
        == data.fingerprint(row["question"], [(t, "".join(z)) for t, z in pairs])
    )
    assert doc["order"] == pred["order"] and len(pairs) == len(pred["pages"])
    pair, facts, bad, bank = reference(row)
    assert (pair is not None) == prior["assigned"]
    assert prior["cluster"] == sorted(set(row["supporting_facts"]["title"]))
    for k in ("seen_question", "seen_body", "index_body"):
        assert prior[k] == doc[k]
    layout = None
    if press is not None:
        layout = [
            geometry(press, title, parts, image)
            for (title, parts), image in zip(pairs, pictures, strict=True)
        ]
    else:
        assert all(
            len(t) == s["title"] and len("".join(body)) == s["body"]
            for (t, body), s in zip(pairs, pred["pages"], strict=True)
        )
    measures = {}
    assert set(pred["answers"]) == set(MODES)
    for name in MODES:
        item = assign(
            pred["answers"][name], row["answer"], bank, pair, facts, layout, name
        )
        compare(item, prior["scores"][name])
        measures[name] = item
    return dict(
        id=row["id"],
        view=prior["view"],
        bad_fact=bad,
        clean=not (doc["seen_question"] or doc["seen_body"] or doc["index_body"]),
        scores=measures,
        images=0 if layout is None else len(layout),
    )


def stats(rows):
    scores = {}
    for arm in MODES:
        keys = KEYS + ("visible", "cited")
        scores[arm] = (
            {
                k: sum(r["scores"][arm][k] for r in rows)
                for k in keys
                if k in rows[0]["scores"][arm]
            }
            if rows
            else {}
        )
    return dict(
        size=len(rows),
        ambiguous_or_missing_sentences=sum(r["bad_fact"] for r in rows),
        pages=sum(r["images"] for r in rows),
        totals=scores,
    )


def gaps(rows, draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    controls = ["individual", "all"]
    values = np.array(
        [
            [
                r["scores"]["linked"]["support"] - r["scores"][a]["support"]
                for a in controls
            ]
            for r in rows
        ],
        np.int8,
    )
    n = len(rows)
    blocks = []
    for start in range(0, draws, 64):
        ids = rng.integers(n, size=(min(draws - start, 64), n))
        blocks.append(values[ids].mean(1))
    curve = np.vstack(blocks)
    return {
        arm: dict(
            delta=float(values[:, i].mean()),
            ci=np.percentile(curve[:, i], [2.5, 97.5]).tolist(),
            wins=int((values[:, i] > 0).sum()),
            losses=int((values[:, i] < 0).sum()),
        )
        for i, arm in enumerate(controls)
    }


def equal_view(shadow, printed, reported):
    assert [x["id"] for x in shadow] == [x["id"] for x in printed]
    result = {}
    for arm in MODES:
        transitions = {}
        a = [x["scores"][arm] for x in shadow]
        b = [x["scores"][arm] for x in printed]
        for key in KEYS:
            if key not in a[0]:
                continue
            table = Counter((x[key], y[key]) for x, y in zip(a, b, strict=True))
            t = dict(
                digital=table[1, 1] + table[1, 0],
                printed=table[1, 1] + table[0, 1],
                retained=table[1, 1],
                lost=table[1, 0],
                gained=table[0, 1],
            )
            if key in ("pair", "joint", "exact"):
                assert t == reported[arm]["correct_pair" if key == "pair" else key]
            transitions[key] = t
        transitions["digital_exact_still_located"] = sum(
            x["exact"] * y["located"] for x, y in zip(a, b, strict=True)
        )
        result[arm] = transitions
    return result


def authenticate(result, freeze):
    if not result or not freeze or not __debug__ or sha(score.OUT) != result:
        raise ValueError("Supply both published seals")
    doc = read(score.OUT)
    assert doc["freeze"] == freeze and doc["code"] == sha(score.__file__)
    assert doc["ledger"] == sha(score.ITEMS)
    signed = seal.verify(freeze)
    assert signed["binding"]["pins"] == PINS
    assert tuple(emit.LAYERS) == MODES
    assert sha(data.PUB / "address.md") == PLAN
    return doc, signed


def originals():
    # Called only downstream of the complete response and grade archives.
    path = data.files()[-1]
    names = ["id", "question", "context", "supporting_facts", "answer"]
    for chunk in pq.ParquetFile(path).iter_batches(
        columns=names, batch_size=128, use_threads=False
    ):
        yield from chunk.to_pylist()


def main(result, freeze):
    t = perf_counter()
    os.umask(0o077)
    root = data.src.bounds(10, False)
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError(OUT)
    doc, signed = authenticate(result, freeze)

    def dependencies():
        return {
            str(p): sha(p)
            for p in (
                SCRIPT,
                score.__file__,
                seal.__file__,
                printer.__file__,
                paper.__file__,
                data.PUB / "address.md",
                "tests/test_collection_locations.py",
            )
        }

    binding = dependencies()
    print_doc, priority = paper.verify(PINS[1])
    roster = paper.requests(data.verify(PINS[0]))

    def records(view):
        return load_rows(emit.paths(view)[1], read(emit.paths(view)[0])["rows"])

    prior = {k: [] for k in emit.VIEWS}
    for row in load_rows(score.ITEMS, doc["ledger"]):
        prior[row["view"]].append(row)
    digital = []
    chosen = {}
    for i, (meta, r, source, pred) in enumerate(
        zip(roster, prior["digital"], originals(), records("digital"), strict=True)
    ):
        assert r["view"] == "digital"
        digital.append(record(source, meta, r, pred))
        if meta["print_order"] is not None:
            chosen[i] = source
    assert len(digital) == data.N_DEV and len(chosen) == data.COUNT
    print("digital", len(digital), round(perf_counter() - t, 3), flush=True)
    press = paper.Press()
    printed = []
    shadow = []
    with ZipFile(paper.PATH) as archive:
        for group, r, pred in zip(
            priority, prior["print"], records("print"), strict=True
        ):
            i = group["order"]
            assert group["rank"] == len(printed) == roster[i]["print_order"]
            assert group["id"] == roster[i]["id"] == pred["id"]
            pages = paper.pictures(archive, group)
            printed.append(record(chosen[i], roster[i], r, pred, press, pages))
            shadow.append(digital[i])
            if len(printed) % 32 == 0:
                print(
                    "reconstructed",
                    len(printed),
                    round(perf_counter() - t, 3),
                    flush=True,
                )
    assert stats(printed)["pages"] == print_doc["pages"]
    matched = equal_view(shadow, printed, doc["matched"])
    views = {}
    for name, rows in zip(emit.VIEWS, (digital, printed), strict=True):
        clean = [r for r in rows if r["clean"]]
        view = views[name] = dict(
            all=stats(rows), clean=stats(clean), differences=gaps(rows)
        )
        for key, s in (("all", "all"), ("clean", "no_complete_body")):
            prior_summary = doc["views"][name][s]
            assert view[key]["size"] == prior_summary["size"]
            if view[key]["size"]:
                for arm in MODES:
                    assert (
                        view[key]["totals"][arm]["exact"]
                        == prior_summary["scores"][arm]["exact"]
                    )
    records_out = digital + printed
    ledger = save_rows(LEDGER, records_out)
    assert sum(1 for _ in load_rows(LEDGER, ledger)) == len(records_out)
    assert binding == dependencies() and (doc, signed) == authenticate(result, freeze)
    cost = data.src.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            plan=PLAN,
            bindings=binding,
            freeze=freeze,
            result=result,
            predictions=len(records_out) * len(MODES),
            ledger=ledger,
            seed=SEED,
            draws=DRAWS,
            views=views,
            matched=matched,
            shadow=stats(shadow),
            verified=True,
            cost=cost,
        ),
    )
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
