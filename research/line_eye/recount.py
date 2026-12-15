"""Independent recovery of spellings, image selections and clustered intervals from saved observations."""

from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import struct
import sys

import numpy as np
from PIL import Image
from io import BytesIO

from equisymbol import code
from equisymbol.optics import press
from radial.ilm.paper import BookInput
from radial.ilm.tokens import lexicon
from research import grade_stream_dialogue as dialogue
from research.line_eye import run, compare, reading, sources
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

DEST = sources.PUBLIC / "recount.json"


class Edit:
    """Exact unit edits from bit-vector differences of successive DP columns."""

    def __init__(self, key):
        self.matches = defaultdict(int)
        self.n = len(key)
        for i, c in enumerate(key):
            self.matches[c] |= 1 << i

    def distance(self, sequence):
        if not self.n:
            return len(sequence)
        high = 1 << (self.n - 1)
        up, down, cost = -1, 0, self.n
        for c in sequence:
            m = self.matches.get(c, 0)
            a = m | down
            b = (((m & up) + up) ^ up) | m
            left = down | ~(b | up)
            right = up & b
            cost += bool(left & high) - bool(right & high)
            left = (left << 1) | 1
            up = (right << 1) | ~(a | left)
            down = a & left
        return cost


def reference(info):
    q = dialogue.sources()
    items = sources.old.panel.inputs(sources.old.PANEL)
    assert info["plan"] == run.train.PLAN
    reg = sources.enroll.authorize(sources.PAGES)
    labels = list(load_rows(sources.enroll.LABELS, reg["labels"]))
    for j, v in enumerate(items):
        assert v["index"] == j // 4 and v["example"] == j
        question = v["question"]
        for face in ("sans", "serif"):
            yield question, q[j // 4][0]
    for j, (_, text) in enumerate(sources.text_inputs()):
        for face in ("regular", "ming"):
            yield text, labels[j // 2]
    for row in load_rows(reading.TEXT, read(reading.NOTE)["references"]):
        for face in ("sans", "serif"):
            yield row["text"], None


def slots(hits, im):
    """Recover inferred cells independently from the observed group winners and camera."""
    if im["status"] != "ok":
        return [], []
    d = im["letters"]
    plain = [r[8] for r in d]
    revised = plain.copy()
    if d and d[0][5]:
        received = np.array([a[5] for a in d], dtype=np.int64)
        repaired, changes = code.decode(received, size=28534)
        good = changes >= 0
        if good.any():
            assert np.array_equal((code.encode(repaired[good]) != received[good]).sum(1), changes[good])
        assert all(
            p == (0 if v[4] > 0.5 else int(s) if s > 0 else None) and v[6] == n
            for p, s, n, v in zip(plain, repaired, changes, d, strict=True)
        )
    for j, v in enumerate(d):
        opt = v[11]
        if opt is not None:
            assert v[9] and opt[1] >= opt[3]
            if opt[1] > opt[3]:
                revised[j] = opt[0] + 1
        assert revised[j] == v[10]
    hits.update(
        positions=len(d),
        uncertain=sum(int(a[9]) for a in d),
        changes=sum(p != z for p, z in zip(plain, revised, strict=True)),
    )
    return plain, revised


def observations(summary, manifest, observed):
    alphabet = BookInput("trained").stream(" ").cells + press().cells
    names = [lexicon().known(c) for c in alphabet]
    assert len(set(names)) == len(names) == 28534 and names[0] == " " and None not in names
    hashed = {g.digest: n for n, g in zip(names, alphabet, strict=True)}
    items = zip(
        run.roster(),
        reference(summary),
        observed,
        *(run.records(manifest, k) for k in run.train.net.METHODS),
        strict=True,
    )
    totals = Counter()
    for j, ((group, i, style, key, png), (text, entity), grade, *raws) in enumerate(items):
        assert (
            grade["index"] == i
            and grade["png"] == key
            and grade["cohort"] == group
            and grade["face"] == style
        )
        t = Edit(text)
        u = Edit("".join(text.split()))
        frame = None
        for method, row in zip(run.train.net.METHODS, raws, strict=True):
            assert row["png"] == key
            raw_decisions, adjusted = slots(totals, row)
            rectangles = [b for _, v in row.get("rectangles", []) for b in v]
            decoded = {}
            for view, seq in (("direct", raw_decisions), ("working", adjusted)):
                g = grade["answers"][method][view]
                s = []
                for pos, value in enumerate(seq):
                    if value is None:
                        if pos not in decoded:
                            if frame is None:
                                frame = Image.open(BytesIO(png)).convert("RGBA")
                            a = frame.crop(rectangles[pos])
                            key_raw = sha256(struct.pack("<II", *a.size) + a.tobytes()).hexdigest()
                            decoded[pos] = hashed.get(key_raw, None)
                        s.append(decoded[pos])
                    else:
                        s.append(names[value])
                assert len(s) == len(rectangles)
                assert g["holes"] == s.count(None)
                assert g["errors"] == t.distance(s) and g["compact_errors"] == u.distance(
                    [x for x in s if x is None or not x.isspace()]
                )
                assert g["exact"] == (list(text) == s)
                if entity:
                    assert g["visible"] == (entity["head"] in s)
                    a = row.get(view, {})
                    r = a.get("reference")
                    hit = bool(r) and s[r["left"] : r["right"]] == [entity["head"]]
                    assert hit == g["title"]
                    totals["titles"] += 1
                    if group == "earlier":
                        assert (a.get("entry") == entity["record"]) == g["record"]
                        totals["records"] += 1
                totals["readings"] += 1
        if j % 512 == 511:
            print("rebuilt", j + 1, flush=True)
    return totals


def intervals(report, rows):
    largest = 0.0
    count = 0
    for group in ("browser", "earlier"):
        for key, stats in report[group].items():
            subset = [
                r
                for r in rows
                if r["cohort"] == group
                and key
                in (
                    "_".join(([r["split"]] if group == "browser" else []) + [r["language"], r["face"]]),
                    r["split"] + "_" + r["language"],
                )
            ]
            assert len(subset) == stats["summary"]["n"]
            for row in stats["paired"].values():

                def outcome(x, arm, method):
                    if arm in x["answers"]:
                        return int(x["answers"][arm][method][row["outcome"]])
                    return int(x[arm])

                sums = Counter()
                counts = Counter()
                signs = Counter()
                for x in subset:
                    d = outcome(x, row["first"], row["view"]) - outcome(
                        x, row["second"], row["control_view"]
                    )
                    sums[x["unit"]] += d
                    counts[x["unit"]] += 1
                    signs[d] += 1
                assert (signs[1], signs[-1], signs[0]) == (row["gain"], row["loss"], row["same"])
                n = len(sums)
                assert len(set(counts.values())) == 1 and n == row["units"]
                freq = np.array([sums[i] for i in sorted(sums)], dtype=np.int16)
                rng = np.random.default_rng(8125241)
                draws = np.concatenate([freq[rng.integers(n, size=(250, n))].sum(1) for t in range(40)])
                residual = np.abs(
                    np.r_[freq.sum(), np.percentile(draws, [2.5, 97.5])] / len(subset)
                    - np.r_[row["delta"], row["bounds"]]
                )
                largest = max(largest, float(np.max(residual)))
                count += 1
    assert largest < 1e-12 and count > 100
    return dict(intervals=count, largest=largest)


def main(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or not pin or sha(compare.REPORT) != pin or DEST.exists():
        raise ValueError("Need external result SHA and fresh target")
    info = read(compare.REPORT)
    m = run.seal(info["freeze"])
    rows = list(load_rows(compare.GRADES, info["grades"]))
    assert len(rows) == run.COUNT
    counts = observations(info, m, rows)
    assert (
        counts["readings"] == run.COUNT * 8
        and counts["titles"] == 4096 * 8
        and counts["records"] == 2048 * 8
    )
    stats = intervals(info, rows)
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(DEST, dict(input=pin, script=sha(__file__), counts=counts, paired=stats, cost=cost))
    print(sha(DEST), counts, stats, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
