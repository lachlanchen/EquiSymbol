"""Are errors attributable to the pointer or to the subject's proposed glyph?"""

from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import struct
import sys
import numpy as np

from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.line_eye import compare, run, measures, material

ROOT = run.data.PUBLIC / "alignment"
PLAN = "e105dbcdf50806fec44f72dc503b36b5f52fc2c42c238d7bb149ee0de66bf103"
NOTE = ROOT / "result.json"
ROWS = run.data.LOCAL / "locations.jsonl.gz"


def prefixes(key, values):
    """Final row of all prefix distances via bit differences, for arbitrary glyph hashes."""
    n = len(key)
    if not n:
        return list(range(len(values) + 1))
    matches = defaultdict(int)
    for i, h in enumerate(key):
        matches[h] |= 1 << i
    scores = [n]
    bit = 1 << (n - 1)
    up, down = -1, 0
    for h in values:
        m = matches.get(h, 0)
        p = m | down
        q = (((m & up) + up) ^ up) | m
        inc = down | ~(q | up)
        dec = up & q
        scores.append(scores[-1] + bool(inc & bit) - bool(dec & bit))
        inc = (inc << 1) | 1
        up = (dec << 1) | ~(p | inc)
        down = p & inc
    return scores


def feasible(x, y, i):
    """All possible counterparts of a specified site along optimal edit paths."""
    if not 0 <= i < len(x):
        raise ValueError("Need a source position")
    a = prefixes(x[:i], y)
    b = prefixes(x[i + 1 :][::-1], y[::-1])[::-1]
    diagonal = [a[j] + (x[i] != g) + b[j + 1] for j, g in enumerate(y)]
    removal = min(p + 1 + q for p, q in zip(a, b, strict=True))
    best = min([removal, *diagonal])
    return best, [j for j, v in enumerate(diagonal) if v == best], removal == best


def placement(x, y, i, span):
    d, sites, gap = feasible(x, y, i)
    state = "deleted" if not sites else "ambiguous" if gap or len(sites) > 1 else "unique"
    info = dict(cost=d, case=state, options=len(sites), can_delete=gap)
    if state == "unique":
        j = sites[0]
        choice = span == (j, j + 1)
        symbolic = y[j] == x[i]
        info.update(
            position=j,
            placed=choice,
            drawn=symbolic,
            joint=("chosen" if choice else "missed") + ("_correct" if symbolic else "_wrong"),
        )
    return info


def histogram():
    material.verify(run.train.TRAIN)
    y = np.fromfile(material.STORE / "labels.u16", np.uint16)
    hist = np.bincount(y, minlength=run.train.net.ALPHABET + 1)[1:]
    assert hist.shape == (28534,) and hist.sum() == 3236086 and hist[0] == 350144
    return hist


def each(info, observations):
    audit = measures.Audit(info["control"])
    freq = histogram()
    table = {h: int(n) for h, n in zip(audit.symbols, freq, strict=True)}
    roster = zip(
        run.roster(),
        load_rows(compare.GRADES, info["grades"]),
        *(run.records(observations, m) for m in compare.METHODS),
        strict=True,
    )
    for j, ((c, i, face, png, raw), grades, *outputs) in enumerate(roster):
        if c == "paragraph":
            continue
        keys = run.signature(c, i, face, png)
        assert all(all(r[k] == v for k, v in keys.items()) for r in [grades, *outputs])
        meta, text, title, ref = audit.answer(c, i, face, png)
        x = audit.forms(text)
        n = table.get(title, -1)
        group = (
            "outside"
            if n < 0
            else "zero"
            if not n
            else "rare"
            if n < 10
            else "medium"
            if n < 100
            else "frequent"
        )
        count = x.count(title)
        im = run.photo(raw)
        for m, out in zip(compare.METHODS, outputs, strict=True):
            results = {}
            letter = out.get("letters", [])
            boxes = [b for _, cells in out.get("rectangles", []) for b in cells]
            assert len(boxes) == len(letter)
            for view, at in (("direct", 8), ("working", 10)):
                grade = grades["answers"][m][view]
                y = []
                for h, box in zip(letter, boxes, strict=True):
                    if h[at] is None:
                        g = im.crop(box)
                        y.append(sha256(struct.pack("<II", *g.size) + g.tobytes()).digest())
                    else:
                        y.append(audit.symbols[h[at]])
                a = out.get(view, {})
                if y:
                    assert measures.digest(y) == a["ink"]
                span = measures.title(a["reference"], y) if a.get("status") == "ok" else None
                selected = span is not None and y[span[0] : span[1]] == [title]
                assert selected == grade["title"] and (title in y) == grade["visible"]
                assert grade["full"] == (tuple(y) == x)
                align = (
                    placement(x, y, x.index(title), span)
                    if count == 1
                    else dict(case="multiple" if count else "no_shape")
                )
                results[view] = dict(
                    visible=grade["visible"], selected=selected, full=grade["full"], **align
                )
            yield dict(
                position=j,
                method=m,
                panel=c,
                split=meta["split"],
                language=meta["language"],
                face=face,
                occurrences=count,
                fit=n,
                group=group,
                **results,
            )


def aggregate(groups, out):
    for v in run.VIEWS:
        r = out[v]
        dst = groups[v]
        dst["pages"] += 1
        for k in ("visible", "selected", "full"):
            dst[k] += int(r[k])
        dst[r["case"]] += 1
        if r["case"] == "unique":
            dst[r["joint"]] += 1
    for key in ("selected", "visible"):
        a, b = out["direct"][key], out["working"][key]
        groups["transition"][
            key + ("_kept" if a and b else "_gained" if b else "_lost" if a else "_neither")
        ] += 1


def main(pin):
    t = perf_counter()
    root = cpu()
    if not __debug__ or sha(compare.REPORT) != pin or sha(ROOT / "method.md") != PLAN:
        raise ValueError("Expected the verified original and plan")
    if ROWS.exists() or NOTE.exists():
        raise FileExistsError("Do not overwrite")
    info = read(compare.REPORT)
    observations = run.seal(info["freeze"])
    digest = save_rows(ROWS, each(info, observations))
    result = defaultdict(lambda: defaultdict(Counter))
    n = 0
    for r in load_rows(ROWS, digest):
        for group in ("all", r["group"]):
            for part in ("all", r["language"], "/".join((r["split"], r["language"], r["face"]))):
                key = "/".join((r["panel"], r["method"], part, group))
                aggregate(result[key], r)
        n += 1
    assert n == 4096 * 4
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    write(
        NOTE,
        dict(
            input=pin,
            plan=PLAN,
            code=sha(__file__),
            rows=digest,
            observations=n,
            totals=result,
            cost=cost,
        ),
    )
    print(sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
