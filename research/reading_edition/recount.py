"""Recompute one-to-one alignment from raw source edges and emitted pixel slots."""

from fractions import Fraction
from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import sys
import numpy as np
from PIL import Image
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import reading
from . import study as s
from .study import c, choose


def rotate(box, w, h, n):
    a, b, x, y = box
    return (
        box,
        (b, w - x, y, w - a),
        (w - x, h - y, w - a, h - b),
        (h - y, a, h - b, x),
    )[n]


def overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))

    def size(r):
        return (r[2] - r[0]) * (r[3] - r[1])

    return Fraction(x * y, size(a) + size(b) - x * y)


def optimum(camera, ref, size):
    """Exact assignment over subsets of used references, allowing skipped slots."""
    dp = {0: (Fraction(0), (), 1)}
    for m in camera["items"]:
        r = m["original"]["box"]
        weights = [overlap(r, rotate(b, *size, camera["turns"])) for b in ref]

        def extend(mask, i, score, indices, ways):
            if score > nxt.get(mask, (-1, None, None))[0]:
                nxt[mask] = (score, indices + (i,), ways)
            elif score == nxt[mask][0]:
                old, p, count = nxt[mask]
                nxt[mask] = (old, p, count + ways)

        nxt = {}
        for mask, (score, idx, ways) in dp.items():
            extend(mask, -1, score, idx, ways)
            for j, v in enumerate(weights):
                if v >= Fraction(1, 2) and not mask & (1 << j):
                    extend(mask | (1 << j), j, score + v, idx, ways)
        dp = nxt
    best = max(v[0] for v in dp.values())
    answers = [(v[1], v[2]) for v in dp.values() if v[0] == best]
    return answers[0][0], sum(v for _, v in answers)


def emitted(packet, turn, slots):
    if "answer" not in turn:
        return False, [], 0
    key = turn["answer"]["packet"]
    raw = packet.read(key + ".eqg")
    assert c.digest(raw) == key
    shown = reading.opaque(raw)
    at = letters = 0
    live = turn["answer"]["record"]
    closed = live["stop"] in {"stop", "close"}
    numbers = []
    for group in live["parts"]:
        if "mark" in group:
            assert group["cells"] == 1 and shown.cells[at].digest == group["mark"]
            numbers.append(slots.index(group["mark"]))
        else:
            text = group["text"]
            if text is None:
                closed = False
            else:
                letters += sum(1 for x in text if x.isalpha())
        at += group["cells"]
    assert at == len(shown) and numbers == [m["number"] - 1 for m in turn["aligned"]]
    return closed, numbers, letters


def check_geometry(row):
    regions = row["bounds"]
    if not regions:
        assert row["geometry"]["status"] == "empty"
        return
    if len(regions) > 8192:
        assert row["geometry"]["status"] == "oversized"
        return

    def price(xs):
        assert xs
        x, y, u, v = zip(*xs, strict=True)
        return max(168960, 192 * (max(u) - min(x)), 880 * (max(v) - min(y)))

    geo = row["geometry"]
    k = min(len(regions), 9)
    assert geo["k"] == len(geo["breaks"]) == k
    boundaries = [0] + geo["breaks"]
    assert boundaries[-1] == len(regions)
    assert geo["best"] == max(
        price(regions[i:j]) for i, j in zip(boundaries, boundaries[1:])
    )
    step = [len(regions) * i // k for i in range(k + 1)]
    assert geo["equal"] == max(price(regions[i:j]) for i, j in zip(step, step[1:]))
    # Greedy reach at b-1, extending each feasible prefix by binary search.
    at = 0
    for _ in range(k):
        left = at
        right = len(regions) + 1
        while left + 1 < right:
            middle = (left + right) // 2
            if price(regions[at:middle]) >= geo["best"]:
                right = middle
            else:
                left = middle
        at = left
        assert at < len(regions)


def main(pin):
    start = s.begin("recount")
    res = s.read("result", pin)
    hist = s.read("sealed", res["seal"])
    raw = s.read("write", hist["write"])
    book = c.read(choose.E / "review.json", s.REFERENCE)
    truth = c.read(choose.W / "references.json", book["private"])
    cases = c.read(choose.OUT, s.SOURCE)["cases"]
    old = c.read(choose.E / "result.json", s.OLD)
    old_grades = list(c.consume(choose.W / "judgments.jsonl.gz", old["judgments"]))
    records = list(c.consume(s.W / "answers.jsonl.gz", raw["outputs"]))
    numbers = list(c.consume(s.W / "grades.jsonl.gz", res["private"]))
    deltas = {name: [] for name in choose.BOOKS}
    counts = {name: {v: Counter() for v in s.VIEWS} for name in choose.BOOKS}
    visited = 0
    with ZipFile(c.check(s.W / "packets.zip", raw["packets"])) as packets:
        for row, src, ref, note, prior in zip(
            records[:64], cases, truth, numbers, old_grades, strict=True
        ):
            assert src["png"] == ref["png"] == row["source"] == prior["png"]
            check_geometry(row)
            ids, ways = optimum(row["camera"], ref["boxes"], src["size"])
            assert (
                ways == 1
            ), "Multiple optimal alignments require an explicit sensitivity analysis"
            qs = [
                q
                for q in choose.requests.requests(src["ordinal"])
                if q["kind"] == "pair"
            ]
            per_view = []
            for key in s.VIEWS:
                cnt = counts[src["book"]][key]
                exact = []
                prev = []
                for j, (q, turn) in enumerate(
                    zip(qs, row["views"][key]["turns"], strict=True)
                ):
                    visited += 1
                    slots = [m["original"]["digest"] for m in row["camera"]["items"]]
                    done, nums, letters = emitted(packets, turn, slots)
                    selected = [ids[v] for v in nums]
                    required = [
                        ref["labels"].index(t)
                        for t in q["labels"]
                        if t in ref["labels"]
                    ]
                    hit = done and selected == required
                    exact.append(hit)
                    item = note["turns"][j]
                    observation = item["methods"][key]
                    assert (
                        observation["actual"] == selected and item["target"] == required
                    )
                    assert (
                        observation["letters"] == letters
                        and observation["exact"] == hit
                    )
                    oldrow = next(
                        t for t in prior["arms"][key] if t["question"] == q["prompt"]
                    )
                    prev.append(oldrow["exact"])
                    cnt.update(
                        dict(
                            all=1,
                            exact=hit,
                            old=prev[-1],
                            distinct=len(set(required)) == 2,
                            distinct_exact=hit and len(set(required)) == 2,
                            enough=letters >= 8,
                            enough_exact=hit and letters >= 8,
                            valid=done,
                        )
                    )
                cnt.update(dict(both=all(exact), old_both=all(prev)))
                per_view.append(int(all(exact)))
            deltas[src["book"]].append(per_view[1] - per_view[0])
        for i, ((path, qs), fixture) in enumerate(
            zip(s.shipping(), records[64:], strict=True)
        ):
            page = c.read(s.PAGES, s.SHIPPING)["cases"]["rows"][i]
            assert page["name"] == path.stem
            with Image.open(BytesIO(path.read_bytes())) as im:
                expected = [
                    Glyph.from_image(im.crop(box)).digest for box in page["boxes"]
                ]
            for j, turn in enumerate(fixture["views"]["automatic"]["turns"]):
                visited += 1
                done, idx, _ = emitted(packets, turn, turn["input"]["slots"])
                chain = [turn["input"]["slots"][x] for x in idx]
                key = expected[page["expected"][j]]
                item = res["shipping"][i * 2 + j]
                assert (
                    item["actual_digests"] == chain and item["expected_digest"] == key
                )
                assert item["exact"] == (done and chain == [key])
    rng = np.random.Generator(np.random.PCG64(1200509))
    scores = []
    for name in choose.BOOKS:
        for mode, tab in counts[name].items():
            figures = res["estimates"]["editions"][name]["arms"]
            assert all(
                figures[mode][k] == v for k, v in tab.items() if not k.startswith("old")
            )
            assert tab["old"] == figures["prior_" + mode]["exact"]
            assert tab["old_both"] == figures["prior_" + mode]["both"]
        draws = (
            rng.choice(deltas[name], size=320000, replace=True)
            .reshape(10000, 32)
            .mean(axis=1)
        )
        scores.append(draws)
        assert (
            np.percentile(draws, [2.5, 97.5]).tolist()
            == res["estimates"]["editions"][name]["spelling_minus_horizontal"]["ci"]
        )
    assert (
        np.percentile(np.mean(scores, axis=0), [2.5, 97.5]).tolist()
        == res["estimates"]["all"]["spelling_minus_horizontal"]["ci"]
    )
    assert visited == 264
    s.publish(
        "recount",
        start,
        res["bindings"] | s.bind(s.path("result"), s.R / "recount.py"),
        result=pin,
        history=visited,
        assignments=64,
        intervals=3,
        geometry=64,
        counts=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
