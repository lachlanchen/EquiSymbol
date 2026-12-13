"""Independent coverage and answer audit for continuous images.

A right-to-left sweep finds the first box covering each ink pixel after a start.
The order statistics of these first covers decide feasibility in overlapping
rectangles without rescoring every possible end point.
"""

from __future__ import annotations

from base64 import b64decode
from collections import Counter
from hashlib import sha256
from io import BytesIO
import re
import sys
import struct
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

from radial.stream_exchange import loads
from radial.stream_selection_base import lexicon
from research import prepare_stream_paper_questions as data
from research import read_stream_paper_questions as collector
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

FILE = "research/check_stream_paper_answers.py"
OUT = data.PUBLIC / "verification.json"
SUMMARY = data.PUBLIC / "result.json"
ARMS = ("original", "reading", "dual")


def digest(b):
    return sha256(b).hexdigest()


def parse(wire):
    """Parity on the basis vectors identifies the row. Test every other bit as well."""
    bits = np.unpackbits(np.frombuffer(wire, np.uint8)).reshape(1152, 2)
    assert np.all(bits.sum(1) == 1)
    values = []
    for part in (bits[:1024, 0], bits[1024:, 0]):
        w = sum(int(part[1 << j]) << j for j in range(len(part).bit_length() - 1))
        assert all(int(x) == bin(i & w).count("1") % 2 for i, x in enumerate(part))
        values.append(w)
    lo, size = values
    assert size < 96 and lo + size < 1024
    return [lo, lo + size + 1]


def ranges(text, acceptable):
    spans = set()
    for s in acceptable:
        assert s.strip() and s in text
        spans.update(
            (m.start(), m.start() + len(s)) for m in re.finditer("(?=" + re.escape(s) + ")", text)
        )
    return sorted(spans)


def coordinates(points, shape, turns, deskew):
    h, w = map(int, shape)
    xy = np.column_stack([points % w, points // w]).astype("i8")
    if deskew:
        angle = np.deg2rad(-float(deskew))
        cosine, sine = np.cos(angle), np.sin(angle)
        origin = np.array([(w - 1) / 2, (h - 1) / 2])
        xy = np.rint((xy - origin) @ np.array([[cosine, -sine], [sine, cosine]]) + origin).astype("i8")
    x, y = xy.T
    return ((x, y, w, h), (h - y - 1, x, h, w), (w - x - 1, h - y - 1, w, h), (y, w - x - 1, h, w))[
        turns % 4
    ]


class Sweep:
    def __init__(self, locations, who, shape, layout, n, turns=0, deskew=0.0):
        x, y, w, h = coordinates(locations, shape, turns, deskew)
        self.who = who.astype("i8")
        assert len(x) == len(who) and self.who.min() >= 0 and self.who.max() < n
        self.n = n
        self.total = np.bincount(self.who, minlength=n)
        self.cuts = []
        self.relevant = []
        self.by_letter = {}
        self.size = (w, h)
        # Direct rectangle containment, with a row cache only for speed.
        ys = {}
        for box, *other in layout:
            if box is None:
                indices = np.empty(0, np.int64)
            else:
                left, top, right, bottom = box
                assert 0 <= left < right <= w and 0 <= top < bottom <= h
                if (top, bottom) not in ys:
                    ys[top, bottom] = np.nonzero((y >= top) & (y < bottom))[0]
                rows = ys[top, bottom]
                inside = x[rows]
                indices = rows[(inside >= left) & (inside < right)]
            self.cuts.append(indices)
            self.relevant.append(set(self.who[indices].tolist()))

    def first(self, start, end):
        # The order of equal coordinates does not matter. Preserve distinct labels.
        a = np.full(len(self.who), len(self.cuts), np.int32)
        for j in reversed(range(start, end)):
            a[self.cuts[j]] = j
        return a

    def intervals(self, spans, strict=False):
        levels = []
        for u, v in spans:
            take = (np.arange(self.n) >= u) & (np.arange(self.n) < v)
            assert self.total[take].sum()
            need = self.total if strict else (9 * self.total + 9) // 10
            limit = 0 if strict else self.total // 10
            levels.append((take, need * take, np.where(take, self.total, limit)))
        return levels

    def covers(self, span, levels):
        a, b = span
        assert 0 <= a < b <= len(self.cuts) and b - a <= 96
        counts = np.bincount(self.who[self.first(a, b) < b], minlength=self.n)
        return any(
            bool(np.all(counts >= minima) and np.all(counts <= maxima)) for _, minima, maxima in levels
        )

    def possible(self, levels):
        # At each start, take the shortest prefix reaching every required quota.
        # A shorter prefix loses wanted ink. A longer one cannot remove contamination.
        fallback = len(self.cuts)
        earliest = np.full(len(self.who), fallback, np.int32)
        targets = []
        for take, minimum, maximum in levels:
            required = np.flatnonzero(take & (minimum > 0))
            criteria = []
            for i in sorted(required, key=lambda t: -int(minimum[t])):
                if i not in self.by_letter:
                    self.by_letter[i] = np.flatnonzero(self.who == i)
                criteria.append((self.by_letter[i], int(minimum[i]) - 1))
            targets.append((set(required), criteria, maximum))
        for j in range(fallback - 1, -1, -1):
            earliest[self.cuts[j]] = j
            for which, criteria, bounds in targets:
                if not self.relevant[j].intersection(which):
                    continue
                last = j
                for points, k in criteria:
                    last = max(last, int(np.partition(earliest[points], k)[k]))
                    if last >= min(fallback, j + 96):
                        break
                else:
                    if np.all(np.bincount(self.who[earliest <= last], minlength=self.n) <= bounds):
                        return True
        return False


def upright(blob, row):
    with Image.open(BytesIO(blob)) as source:
        arr = np.array(source.convert("RGBA"))
    if row["deskew"]:
        h, w = arr.shape[:2]
        m = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), -float(row["deskew"]), 1)
        arr = cv2.warpAffine(arr, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255,) * 4)
    return np.rot90(arr, (4 - int(row["angle"])) % 4)


def visual(source):
    return [(v.width, v.height, v.rgba) for v in source]


def finger(values):
    t = sha256(b"folio/1")
    for w, h, rgba in values:
        t.update(sha256(struct.pack("<II", w, h) + rgba).digest())
    return t.hexdigest()


def inspect(row, doc, ref, blob, geo, openstream, checks):
    n = doc["length"]
    text = doc["context"]
    angle = row.get("angle", 0)
    r = row.get("reading", "")
    assert len(text) == n and doc["index"] == row["id"] == ref["index"] and doc["track"] == "new"
    layout = row.get("layout", [])
    sweep = Sweep(geo["position"], geo["owner"], geo["shape"], layout, n, angle, row.get("deskew", 0))
    if row.get("error"):
        checks["declined_pages"] += 1
        source = []
    else:
        photo = upright(blob, row)
        assert list(sweep.size) == row["plane"] == list(photo.shape[1::-1])
        source = openstream(row["source"]) if row["source"] else []
        assert len(source) == len(layout) == len(r)
        assert row["source_fp"] == finger(visual(source))
        for (box, method, _, ch, _), g, u in zip(layout, source, r, strict=True):
            if box is None:
                assert method == "layout" and g.text == u
                checks["layout"] += 1
                continue
            a, b, c, d = box
            assert (c - a, d - b, photo[b:d, a:c].tobytes()) == (g.width, g.height, g.rgba)
            proposed = ch if method in ("ink", "midpoint") and ch else "\ufffc"
            assert (g.text if g.text is not None else proposed) == u
            checks["cuts"] += 1
    output = []
    for k in (0, 1):
        candidates = ranges(text, ref["labels"][k]) if not row.get("error") else []
        tolerant = sweep.intervals(candidates)
        exact = sweep.intervals(candidates, True)
        methods = {}
        for a in ARMS:
            item = row["questions"][k][a]
            if not row.get("error"):
                checks["requests"] += 1
                assert item is not None
            else:
                assert item is None
            covered = strict = literal = unnamed = False
            bounds = None
            if item and "reply" in item:
                resp = item["reply"]
                code = b64decode(item["code"], validate=True)
                bounds = parse(code)
                lo, hi = bounds
                assert resp["stop"] == "edge" and resp["arm"] == "paper-" + a
                assert bounds == [resp["left"], resp["right"]] and hi - lo == resp["cells"]
                assert row["source_fp"] == resp["source"] and digest(code) == resp["coordinate"]
                reply = openstream(resp["surface"])
                assert hi <= len(source) and visual(reply) == visual(source[lo:hi])
                assert resp["sha256"] == finger(visual(reply))
                blanks = [j for j, v in enumerate(reply) if v.text is None]
                assert resp["anonymous"] == blanks
                assert (
                    "".join(v.text if v.text is not None else "\ufffc" for v in reply)
                    == resp["projection"]
                )
                covered = sweep.covers(bounds, tolerant)
                strict = sweep.covers(bounds, exact)
                literal = r[lo:hi] in ref["labels"][k]
                unnamed = bool(blanks)
                checks["copied"] += len(reply)
                checks["anonymous"] += len(blanks)
                checks["replies"] += 1
            elif item:
                assert "error" in item
                checks["rejected"] += 1
            methods[a] = dict(
                covered=covered, strict=strict, literal=literal, anonymous=unnamed, bounds=bounds
            )
        output.append(
            dict(
                id=row["id"],
                edition=row["edition"],
                language=doc["language"],
                family=doc["family"],
                question=k,
                occurrences=len(candidates),
                possible=sweep.possible(tolerant),
                strict=sweep.possible(exact),
                methods=methods,
            )
        )
    info = dict(
        id=row["id"],
        language=doc["language"],
        edition=row["edition"],
        characters=n,
        returned=len(r),
        exact=r == text,
        edits=Levenshtein.distance(r, text),
    )
    return info, output


def compare(pages, questions):
    assert len(questions) == 2 * len(pages)
    cases = {(r["id"], r["question"]): r for r in questions}
    assert len(cases) == len(questions)
    answers = {}
    both = {}
    data_rows = [(cases[p["id"], 0], cases[p["id"], 1]) for p in pages]
    for m in ARMS:
        vals = [r["methods"][m] for r in questions]
        both[m] = np.array([int(all(x["methods"][m]["covered"] for x in pair)) for pair in data_rows])
        answers[m] = dict(
            questions=len(vals),
            covered=sum(z["covered"] for z in vals),
            both=int(both[m].sum()),
            strict=sum(z["strict"] for z in vals),
            recognized_answer=sum(z["literal"] for z in vals),
            covered_with_unnamed_cells=sum(z["anonymous"] and z["covered"] for z in vals),
            supplied=sum(z["bounds"] is not None for z in vals),
        )
    n = len(pages)
    draws = np.random.default_rng(849113).choice(n, size=(10000, n), replace=True)
    diff = {}
    for m in ["original", "reading"]:
        delta = both["dual"] - both[m]
        samples = np.sort(delta[draws].sum(1) / n)
        lower, upper = np.percentile(samples, [2.5, 97.5])
        diff[m] = dict(
            n=n,
            mean=float(delta.sum() / n),
            lower=float(lower),
            upper=float(upper),
            gains=int(sum(delta == 1)),
            losses=int(sum(delta == -1)),
        )
    return dict(
        articles=n,
        n=2 * n,
        possible=sum(r["possible"] for r in questions),
        reachable_both=sum(all(x["possible"] for x in group) for group in data_rows),
        strict_possible=sum(r["strict"] for r in questions),
        camera={k: sum(p[k] for p in pages) for k in ("edits", "characters", "returned", "exact")},
        methods=answers,
        dual_minus=diff,
    )


def audit(freeze, grade):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and not OUT.exists() and sha(SUMMARY) == grade and sha(collector.OUT) == freeze
    report = read(SUMMARY)
    assert report["freeze"] == freeze and sha(data.panel.KEY) == read(data.panel.REPORT)["references"]
    assert sha(data.PUBLIC.parent / "verification.json") == report["verification"]
    assert sha(data.PUBLIC.parent / "comparison.json") == report["comparison"]
    assert report["script"] == sha("research/grade_stream_paper_questions.py")
    assert report["geometry"] == sha("research/stream_letter_coverage.py")
    observed = collector.verify(freeze)
    by_id = {r["id"]: r for r in read(data.DOC)["roster"]}
    docs = data.panel.inputs(data.SOURCE)
    ref = read(data.panel.KEY)
    printer = data.Printer()
    assert sha(data.PAGES / "geometry.zip") == read(data.DOC)["files"]["geometry.zip"]
    pages = []
    questions = []
    checks = Counter()
    used = set()
    rendered = set()
    _, joint = lexicon()
    with ZipFile(data.PAGES / "geometry.zip") as geo, ZipFile(
        data.PAGES / "images.zip"
    ) as pictures, ZipFile(collector.ROOT / "ink.zip") as ink:

        def openstream(key):
            body = ink.read(key)
            assert digest(body) == key
            used.add(key)
            return joint.read(loads(body, joint)).cells.cells

        for r in observed:
            i = r["id"]
            info = by_id[i]
            g = geo.read(info["geometry"])
            page = pictures.read(r["image"])
            assert digest(g) == info["geometry"] and digest(page) == r["image"]
            with np.load(BytesIO(g), allow_pickle=False) as pack:
                if i not in rendered:
                    im, coords, owners, _ = printer.paint(docs[i]["context"])
                    assert tuple(im.shape) == tuple(pack["shape"])
                    assert np.array_equal(coords, pack["position"]) and np.array_equal(
                        owners, pack["owner"]
                    )
                    both = data.editions(im)
                    assert [digest(b) for b in both] == [info["images"][t] for t in ("clean", "noisy")]
                    rendered.add(i)
                p, answers = inspect(r, docs[i], ref[i], page, pack, openstream, checks)
            pages.append(p)
            questions.extend(answers)
            if len(pages) % 50 == 0:
                print("replayed", len(pages), flush=True)
        assert used == set(ink.namelist()) and len(used) == len(ink.namelist())
    assert checks == report["checks"] and len(rendered) == 172 and len(questions) == 688
    for name, values in [("pages", pages), ("questions", questions)]:
        f = name + ".jsonl.gz"
        truth = list(load_rows(data.ROOT / "scores" / f, report["files"][f]))
        assert len(values) == len(truth)
        for i, (rebuilt, row) in enumerate(zip(values, truth, strict=True)):
            assert rebuilt == row, (f, i)
    for lang, v in report["results"].items():
        for condition, t in v.items():

            def section(dataset):
                return [s for s in dataset if (s["language"], s["edition"]) == (lang, condition)]

            assert compare(section(pages), section(questions)) == t
    decision = {
        m: all(report["results"][k]["clean"]["dual_minus"][m]["lower"] > 0 for k in ("en", "zh"))
        for m in ("reading", "original")
    }
    assert decision == report["superiority"]
    write(
        OUT,
        dict(
            freeze=freeze,
            score=grade,
            script=sha(FILE),
            articles=len(rendered),
            editions=len(pages),
            questions=len(questions),
            checks=dict(checks),
            trials=3 * len(questions),
            unique_tapes=len(used),
            paired_intervals=8,
            superiority=decision,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), decision, flush=True)


if __name__ == "__main__":
    audit(*sys.argv[1:])
