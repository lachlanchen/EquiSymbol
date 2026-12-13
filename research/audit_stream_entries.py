"""Read returned ink and rescore rectangles without calling the learned reader."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import time
import zipfile
import fitz
import numpy as np
from PIL import Image

from radial.stream_exchange import loads
from radial.stream_sign_readings import native
from research.stream_entry_inventory import PUBLIC, source, BOOKS
from research.reserve_stream_entries import SUBSET, RESERVE
from research.questions_stream_entry import INBOX, REQUEST
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

METHODS = (
    "pixels",
    "free/shape",
    "free/letters",
    "free/both",
    "balanced/shape",
    "balanced/letters",
    "balanced/both",
)
FINAL = PUBLIC / "audit.json"


def received(sheet, names, j, joint, record):
    """Compare archived encoded images, all individual pixel words and layout coverage."""
    count = Counter()
    for i, p in enumerate(record["candidates"]):
        payload = {}
        for file, h in p["sha256"].items():
            path = f"{j}-{i}-{file}"
            names.remove(path)
            data = sheet.read(path)
            assert sha256(data).hexdigest() == h
            payload[file] = data
        assert set(payload) == {"answer.png", "answer.eqg", "heading.png"}
        for key, name in [("answer", "answer.png"), ("word", "heading.png")]:
            rect = tuple(
                int(round(s * x)) for s, x in zip(record["size"], p["proposal"][key][:2])
            ) + tuple(int(round(s * x)) for s, x in zip(record["size"], p["proposal"][key][2:]))
            got = Image.open(BytesIO(payload[name])).convert("RGBA")
            orig = record["photo"].crop(rect)
            assert got.size == orig.size and got.tobytes() == orig.tobytes()
            if key == "answer":
                assert tuple(p["box"]) == rect
            count["pngs"] += 1
        stream = joint.read(loads(payload["answer.eqg"], joint))
        assert not any(x or y for x, y in stream.errors) and stream.cells.fingerprint == p["stream"]
        img = Image.open(BytesIO(payload["answer.png"])).convert("RGBA")
        occupied = np.zeros((img.height, img.width), np.int32)
        x = 0
        for (lft, top, r, b), glyph in zip(p["letter_boxes"], stream.cells.cells, strict=True):
            assert 0 <= lft < r <= img.width and 0 <= top < b <= img.height
            assert glyph.rgba == img.crop((lft, top, r, b)).tobytes()
            occupied[top:b, lft:r] += 1
            x += 1
        assert np.min(occupied) == np.max(occupied) == 1
        count["cells"] += x
        count["streams"] += 1
    return count


def overlap(block, listed, gray):
    m = len(block)
    n = len(listed)
    stats = np.zeros((n, m, 6))
    for i, p in enumerate(block):
        word = np.reshape(p["proposal"]["word"], (2, 2)).mean(axis=0)
        xl, y, xr, t = p["box"]
        pred = gray[y:t, xl:xr]
        for k, entry in enumerate(listed):
            a, b, c, d = (np.asarray(entry["right"]) * np.array(gray.shape[::-1] * 2)).astype(int)
            area1 = pred.size
            area2 = (c - a) * (d - b)
            shared = gray[max(b, y) : max(b, y, min(t, d)), max(a, xl) : max(a, xl, min(xr, c))]
            intersect = shared.size
            ratio = intersect / (area1 + area2 - intersect)
            x1, y1, x2, y2 = entry["left"]
            row = int(x1 - 0.03 <= word[0] <= x2 + 0.03 and y1 - 0.005 <= word[1] <= y2 + 0.005)
            inside = np.count_nonzero(shared < 160)
            stats[k, i, :] = [
                row,
                ratio,
                0.0,
                0.0,
                inside / max(1, np.count_nonzero(gray[b:d, a:c] < 160)),
                inside / max(1, np.count_nonzero(pred < 160)),
            ]
    for r in range(m):
        best = np.max(stats[:, r, 1])
        for k in range(n):
            stats[k, r, 2:4] = (stats[k, r, 0] == 1 and stats[k, r, 1] == best) * np.greater_equal(
                best, [0.5, 0.70]
            )
    return stats


def recount(part, claim, joint):
    freeze = PUBLIC / (part + "-freeze.json")
    assert sha(freeze) == claim["freeze"]
    output = read(freeze)
    assert output["challenge"] == claim["challenge"] == sha(REQUEST)
    load = read(REQUEST)
    assert sha(RESERVE) == load["selection"]
    root = SUBSET / ("responses-" + part)
    for name, h in output["files"].items():
        assert sha(root / name) == h
    assert sha(INBOX / part / "key.json") == load[part]["files"]["key.json"]
    assert sha(SUBSET / (part + ".json")) == read(RESERVE)["ledgers"][part]
    key = read(INBOX / part / "key.json")
    cases = read(root / "scores.json")
    labels = read(SUBSET / (part + ".json"))
    totals = Counter()
    all_scores = []
    all_keys = []
    with zipfile.ZipFile(root / "strips.zip") as package:
        names = set(package.namelist())
        assert len(names) == len(package.infolist())
        for j, (record, page) in enumerate(zip(cases, labels, strict=True)):
            with fitz.open(source(page["book"])) as src:
                raw = src.load_page(page["page"] - 1)
                s = 1600 / raw.rect.width
                px = raw.get_pixmap(matrix=fitz.Matrix(s, s), colorspace=fitz.csGRAY)
                img = Image.frombytes("L", (px.width, px.height), px.samples)
            assert (
                record["pixels"]
                == page["pixels"]
                == sha256(f"{img.width},{img.height}:".encode() + img.tobytes()).hexdigest()
            )
            record["photo"] = img.convert("RGBA")
            totals.update(received(package, names, j, joint, record))
            del record["photo"]
            ranked = record["candidates"]
            rstats = overlap(ranked, page["rows"], np.asarray(img))
            reachable = rstats[:, :, 2].sum(axis=1) > 0
            for t, uid in enumerate(record["ids"]):
                meta = key.pop(uid)
                assert meta["page"] == j
                r = meta["row"]
                real = meta["case"] == "present"
                all_keys.append((page["book"], j, meta["method"], real, r, reachable[r]))
                output_scores = []
                for method in METHODS:
                    xs = record["scores"][method][t]
                    if not xs:
                        assert not ranked
                        choice = None
                        v = -2.0
                        data = np.zeros(6)
                    else:
                        assert len(xs) == len(ranked)
                        chosen = max(
                            (x, a["proposal"]["score"], -a["proposal"]["word"][1], -k)
                            for k, (a, x) in enumerate(zip(ranked, xs, strict=True))
                        )
                        choice = -chosen[-1]
                        data = rstats[r, choice]
                        v = xs[choice]
                    assert choice == record["best"][method][t]
                    if part == "test":
                        expected = choice if v >= claim["cutoffs"][method] else None
                        assert record["selections"][method][t] == expected
                    output_scores.append([v, *data])
                    totals["decisions"] += 1
                all_scores.append(output_scores)
                totals["requests"] += 1
        assert not key and not names

    scores = np.asarray(all_scores, dtype=float)
    book, pg, form, present, ref, can = [np.asarray(v) for v in zip(*all_keys, strict=True)]
    cuts = np.array([claim["cutoffs"][k] for k in METHODS])
    p = scores[:, :, 0] >= cuts
    hit = scores[:, :, 3] * p * present[:, None]
    bad = p * (~present)[:, None]
    if part == "dev":
        for col, k in enumerate(METHODS):
            v = scores[:, col, 0]
            best = (0, 0, 2.0)
            for s in np.unique(v[v >= -1.1]):
                accepted = v >= s
                f = (accepted & ~present).sum()
                if f * 20 <= (~present).sum():
                    best = max(best, ((scores[:, col, 3] * accepted * present).sum(), -f, s))
            assert cuts[col] == best[-1]
        counts = hit.sum(axis=0)
        selected = "balanced" if 100 * (counts[3] - counts[6]) <= 2 * sum(present) else "free"
        assert claim["selected"] == selected

    rng = np.random.Generator(np.random.PCG64(20261213))
    weights = {}
    for b in BOOKS:
        pages = sorted(set(pg[book == b]))
        mat = rng.multinomial(len(pages), np.ones(len(pages)) / len(pages), size=10000)
        for s, c in zip(pages, mat.T, strict=True):
            weights[s] = c
    w = np.stack([weights[i] for i in range(len(labels))], axis=1)
    maxerr = 0.0
    for b, section in claim["counts"].items():
        for f, by_model in section.items():
            use = ((book == b) | (b == "all")) & ((form == f) | (f == "all"))
            yes = use & present
            n = yes.sum()
            for i, k in enumerate(METHODS):
                t = by_model[k]
                assert [t[s] for s in ("n", "accepted", "absent", "false", "reachable")] == [
                    n,
                    p[yes, i].sum(),
                    (~present & use).sum(),
                    bad[use, i].sum(),
                    can[yes].sum(),
                ]
                for name, c in [
                    ("row", 1),
                    ("iou", 2),
                    ("strict", 3),
                    ("tight", 4),
                    ("ink_recall", 5),
                    ("ink_precision", 6),
                ]:
                    v = float((scores[yes, i, c] * p[yes, i]).sum())
                    target = t.get(name, t.get("mean_" + name, 0) * n)
                    assert abs(target - v) < 1e-8
                    if name in ("row", "strict"):
                        assert int(scores[yes, i, c].sum()) == t[name + "_no_threshold"]
                totals["groups"] += 1
            for key, stats in claim["intervals"][b][f].items():
                a1, a0 = map(METHODS.index, key.split(" minus "))
                delta = (hit[:, a1] - hit[:, a0])[yes]
                c = np.bincount(pg[yes], weights=delta, minlength=len(labels))
                mult = np.bincount(pg[yes], minlength=len(labels))
                values = (w @ c) / (w @ mult)
                lo, hi = np.percentile(values, [2.5, 97.5])
                maxerr = max(
                    maxerr,
                    abs(lo - stats["interval"][0]),
                    abs(hi - stats["interval"][1]),
                    abs(delta.mean() - stats["delta"]),
                )
                totals["intervals"] += 1
    assert maxerr < 1e-12
    return dict(counts=totals, max_drift=maxerr)


def main(pin):
    tic = time.perf_counter()
    cg = cpu()
    stamp = PUBLIC / "result.json"
    assert __debug__ and sha(stamp) == pin and not FINAL.exists()
    x = read(stamp)
    dev = PUBLIC / "decision.json"
    assert x["decision"] == sha(dev)
    y = read(dev)
    assert all(
        x[q] == y[q] for q in ["challenge", "predictor", "grade_code", "selected", "fits", "cutoffs"]
    )
    joint = native()
    report = {}
    for s, claim in [("dev", y), ("test", x)]:
        report[s] = recount(s, claim, joint)
        print(s, report[s], flush=True)
    write(FINAL, dict(program=sha(Path(__file__)), result=pin, verified=report, cost=receipt(cg, tic)))


if __name__ == "__main__":
    main(sys.argv[1])
