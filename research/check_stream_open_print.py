"""Audit the original private streams without importing or running any predictor weights."""

from __future__ import annotations
from collections import Counter, defaultdict
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile
from time import perf_counter
import sys

from PIL import Image
import numpy as np
from radial.stream_capture import upright
from radial.stream_ink_sheet import sheet
from radial.stream_exchange import loads
from radial.stream_selection_base import lexicon
from research import grade_stream_open_print as grade
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

run = grade.run
src = run.src
OUT = src.PUB / "verification.json"


def edit(pattern, text):
    """Bit-vector Levenshtein distance over scalars."""
    if not pattern:
        return len(text)
    masks = defaultdict(int)
    for i, c in enumerate(pattern):
        masks[c] |= 1 << i
    n = len(pattern)
    edge = 1 << (n - 1)
    pos = -1
    neg = 0
    for c in text:
        eq = masks[c]
        vertical = eq | neg
        equal = (((eq & pos) + pos) ^ pos) | eq
        plus = neg | ~(equal | pos)
        minus = pos & equal
        n += int(bool(edge & plus)) - int(bool(edge & minus))
        plus = (plus << 1) | 1
        minus <<= 1
        pos = minus | ~(vertical | plus)
        neg = plus & vertical
    return n


def shrink(image, box):
    if box is None:
        return None
    a, b, c, d = box
    sub = image[b:d, a:c]
    if not sub.any():
        return None
    ys = np.flatnonzero(sub.any(1))
    xs = np.flatnonzero(sub.any(0))
    return (a + int(xs[0]), b + int(ys[0]), a + int(xs[-1]) + 1, b + int(ys[-1]) + 1)


def edges(hard, a, b):
    if b is None:
        return False, False
    x, y, r, t = a
    u, v, w, z = b
    i, j, k, bottom = max(x, u), max(y, v), min(r, w), min(t, z)
    if i >= k or j >= bottom:
        return False, False
    common = (k - i) * (bottom - j)
    area = (r - x) * (t - y) + (w - u) * (z - v) - common
    if common * 2 < area:
        return False, False
    ink = int(hard[j:bottom, i:k].sum())
    return True, ink * 20 >= 19 * int(hard[y:t, x:r].sum()) and ink * 10 >= 9 * int(hard[v:z, u:w].sum())


def maximum(matrix):
    """Augmenting paths on eligible edges only."""
    owner = {}

    def reach(i, used):
        for j, yes in enumerate(matrix[i]):
            if yes and j not in used:
                used.add(j)
                if j not in owner or reach(owner[j], used):
                    owner[j] = i
                    return True
        return False

    for i in range(len(matrix)):
        reach(i, set())
    return set(owner.values())


def inspect(ink, source, marks, saved):
    estimates = [shrink(ink, v["box"]) for v in marks]
    truth = [shrink(ink, b) for b in source["boxes"]]
    assert all(truth) and [list(t) for t in truth] == source["ink"]
    assert saved["proposed"] == len(marks)
    assert saved["empty"] == sum(b is None for b in estimates)
    reachable = [[edges(ink, a, b) for b in estimates] for a in truth]
    for index, (k, s) in enumerate((("matched", "exact"), ("clean", "in_order"))):
        matrix = [[bool(p[index]) for p in r] for r in reachable]
        credited = set(saved[k])
        optimum = maximum(matrix)
        assert len(optimum) == len(credited)
        assert maximum([r if j in credited else [] for j, r in enumerate(matrix)]) == credited
        assert saved[s] == (len(truth) == len(estimates) and all(r[j] for j, r in enumerate(matrix)))


def streams(z, joint, row, srcpic, tally):
    record = row["archive"]
    pages = {}
    for key, meta in record.items():
        carrier = z.read(meta["stream"])
        assert src.past.digest(carrier) == meta["stream"]
        actual = joint.read(loads(carrier, joint))
        f = actual.cells.strip_labels()
        assert (
            key == f.fingerprint
            and len(f) == meta["size"]
            and src.past.digest(sheet(f)) == meta["visual"]
        )
        pages[key] = f
        tally.update(carriers=1, glyphs=len(f), dynamic=len(actual.objects))
    raw = pages[row["original"]]
    ori = SimpleNamespace(orientation=SimpleNamespace(turns=row["turns"]), deskew=row["skew"])
    view = upright(srcpic, ori)
    assert list(view.size) == row["plane"]
    for g, k in zip(raw.cells, row["cuts"], strict=True):
        if k["box"] is not None:
            assert g.rgba == view.crop(k["box"]).convert("RGBA").tobytes()
            tally["physical"] += 1
        else:
            assert k["method"] == "layout"
    for method, v in row["projection"].items():
        seen = pages[v["visual"]]
        emitted = pages[v["reading"]]
        prev = -1
        marks = {m["position"]: m for m in v["marks"]}
        for j, (g, h, c, i) in enumerate(
            zip(seen.cells, emitted.cells, v["spelling"], v["origins"], strict=True)
        ):
            if i is not None:
                assert i > prev and g == raw.cells[i]
                prev = i
            if c is None:
                assert marks[j]["glyph"] == g.digest and g == h and marks[j]["inserted"] == (i is None)
                if i is None:
                    assert srcpic.crop(marks[j]["box"]).convert("RGBA").tobytes() == g.rgba
                    tally["inserted_returns"] += 1
                else:
                    assert marks[j]["box"] == row["bounds"][i]
                tally["unassigned_returns"] += 1
            else:
                assert i is not None and joint.known(h) == c
        if not run.CONDITIONS[method][1]:
            dropped = set(range(len(raw))) - set(v["origins"])
            assert all(row["cuts"][k]["method"] == "layout" for k in dropped)
        tally["projections"] += 1


def confirm(rows, result):
    for task in ("clean", "noisy", "illustrated", "plain"):
        d = result["documents"][task] if task in grade.PRINT else result["cbeta"][task]
        sub = [r for r in rows if r["kind"] == task]
        assert len(sub) == d["pages"] and sum(v["n"] for v in sub) == d["positions"]
        for arm in grade.ARMS:
            a = [v["arms"][arm] for v in sub]
            assert d["by_arm"][arm]["perfect"] == sum(r["edits"] == 0 for r in a)
            assert d["by_arm"][arm]["errors"] == sum(r["edits"] for r in a)
    ill = {v["pair"]: v for v in rows if v["kind"] == "illustrated"}
    text = {v["pair"]: v for v in rows if v["kind"] == "plain"}
    assert ill.keys() == text.keys()
    expected = result["provisional_pending_recount"]
    ok = True
    for tag in grade.PRINT:
        s = result["documents"][tag]
        diff = s["by_arm"]["scalar"]["errors"] - s["by_arm"]["large"]["errors"]
        assert expected["scalar"][tag] == (100 * diff <= s["positions"])
        ok &= expected["scalar"][tag]
    for arm in run.CONDITIONS:
        d = result["cbeta"]["detection"][arm]
        records = [r["arms"][arm]["detection"] for r in list(ill.values()) + list(text.values())]
        n = sum(len(r["art"]) for r in ill.values())
        p = sum(r["proposed"] for r in records)
        clean = sum(len(r["clean"]) for r in records)
        tn = sum(not r["proposed"] for r in records[len(ill) :])
        passed = sum(
            ill[k]["arms"][arm]["detection"]["in_order"] and not text[k]["arms"][arm]["pictures"]
            for k in ill
        )
        assert d["matched"] == sum(len(r["matched"]) for r in records)
        assert (d["complete"], d["clean"], d["predicted"], d["plain_pages"]) == (
            passed,
            clean,
            p,
            len(text) - tn,
        )
        assert d["clean_f1"] == 2 * clean / (p + n)
        if arm in ("union", "detect"):
            allowed = (
                result["cbeta"]["eligible"] and 40 * clean >= 17 * (p + n) and tn * 10 >= len(text) * 9
            )
            if arm == "union":
                allowed &= d["clean_f1"] > result["cbeta"]["detection"]["detect"]["clean_f1"]
            assert expected[arm] == allowed
    return dict(scalar=ok, regions=expected["detect"], union=expected["union"])


def main(pin):
    now = perf_counter()
    cg = cpu()
    if not pin or sha(grade.OUT) != pin or OUT.exists():
        raise ValueError("Supply an original assessment")
    d = read(grade.OUT)
    assert d["source"] == run.SOURCE and d["program"] == sha(grade.HERE)
    f = run.authenticate(d["output"])
    data = src.roster(run.SOURCE)
    refs = load_rows(src.REFERENCE, data["reference"])
    scores = list(load_rows(grade.LEDGER, d["rows"]))
    tally = Counter()
    _, joint = lexicon()
    used = set()
    with ZipFile(run.PICTURES) as z:
        for idx, ((row, b), t, r) in enumerate(zip(run.rows(d["output"]), refs, scores, strict=True)):
            assert idx == r["id"] == t["id"] == row["id"] and row["key"] == t["key"]
            with Image.open(BytesIO(b)) as image:
                streams(z, joint, row, image, tally)
                hard = np.asarray(image.convert("L")) < 180
            used.update(q["stream"] for q in row["archive"].values())
            for arm, v in r["arms"].items():
                p = row["projection"].get(arm)
                if p is not None:
                    s = "".join(u if u is not None else "\ufffc" for u in p["spelling"])
                    if r["kind"] not in grade.PRINT:
                        inspect(hard, t, p["marks"], v["detection"])
                        tally["mark_checks"] += 1
                else:
                    s = row[arm]
                assert edit(t["text"], s) == v["edits"] and v["exact"] == (t["text"] == s)
                tally["distances"] += 1
            if not idx % 50:
                print(idx + 1, round(perf_counter() - now, 3), flush=True)
        assert set(z.namelist()) == used and len(used) == f["streams"]
    assert len(scores) == f["n"] == d["pages"] == len(data["images"])
    decision = confirm(scores, d)
    write(
        OUT,
        dict(
            freeze=d["output"],
            result=pin,
            source=run.SOURCE,
            code=sha(__file__),
            verified=tally,
            distinct_streams=len(used),
            choices=decision,
            cost=receipt(cg, now),
        ),
    )
    print("Recount", sha(OUT), decision, tally, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
