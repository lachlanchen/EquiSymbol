"""Check title ink against camera windows only after the predictions have closed."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import struct
import sys
from time import perf_counter
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from research import score_ilm_screens as score
from research.stream_legend import sha, write, read
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt
from radial.ilm.tokens import ROOT, TILES
from radial.ilm.paper import BookInput

emit, data = score.emit, score.data
PLAN = "b0bc80f130f38f541aa83dcf9f35c249b7a40d8d783fdc0a5c9470906e425017"
NOTE = data.PUBLIC / "recount.json"
SITE = data.PRIVATE / "sites.jsonl.gz"


def isolate(sentence, head, face, raw):
    """Rebuild every line from its advances with the original baseline."""
    lines = data.wrap(sentence, face)
    mat = Image.new("L", (1008, 48 + 48 * len(lines)), 255)
    pen = ImageDraw.Draw(mat)
    for j, text in enumerate(lines):
        pen.text((24, j * 48 + 60), text, fill=0, font=face, anchor="ls")
    assert np.array_equal(np.asarray(mat), 255 - raw)
    if sentence.count(head) != 1:
        return None, "repeated" if head in sentence else "absent"
    row = next(j for j, t in enumerate(lines) if head in t)
    line = lines[row]
    left = 24 + face.getlength(line[: line.index(head)])
    single = Image.new("L", mat.size, 255)
    ImageDraw.Draw(single).text((left, row * 48 + 60), head, fill=0, font=face, anchor="ls")
    g = 255 - np.asarray(single)
    if not g.any() or not np.array_equal(g[g > 0], raw[g > 0]):
        return None, "different"
    return g, "clear"


def quality(image, ink, windows):
    """Darkness is an integer measure. No interpolation or thresholding."""
    total = int(ink.sum())
    found = []
    best = None
    for i, (x, y, r, b) in enumerate(windows):
        common = int(ink[y:b, x:r].sum())
        if common == 0:
            continue
        included = int(image[y:b, x:r].sum())
        assert common <= min(total, included)
        iou = common / (total + included - common)
        if best is None or best["iou"] < iou:
            best = dict(position=i, iou=iou, mass=total, overlap=common, captured=included)
        if 50 * common >= 49 * max(total, included):
            found.append(i)
    return found, best


def token(image, rect):
    x, y, r, b = rect
    return sha256(struct.pack("<II", r - x, b - y) + image.crop(rect).tobytes()).hexdigest()


def question(tape):
    body = sha256(b"folio/1")
    for s in tape:
        body.update(bytes.fromhex(s))
    return body.hexdigest()


def inspect(key, record, site, grade, typed, pixels, chars, expected):
    raw = record["page"].get(key, {})
    boxes = [tuple(box) for segment in raw.get("index", []) for box in segment["boxes"]]
    data = raw.get("decisions", [])
    assert len(boxes) == len(data) == grade[key]["count"]
    crop = [token(pixels, b) for b in boxes]
    projected = [
        g if h is None or h["gap"] == 0 else chars[h["position"]]
        for g, h in zip(crop, data, strict=True)
    ]
    pos, best = (
        ([], None) if site is None else quality(255 - np.asarray(pixels.convert("L")), site, boxes)
    )
    p = [i for i in pos if projected[i] == expected]
    out = dict(best=best, clean=pos, readable=p)
    for arm, tape in (("raw", crop), ("working", projected)):
        test = raw.get(arm, {})
        result = grade[key][arm]
        yes = test.get("entry") == grade["target_sha"]
        assert yes == result["correct"] and (expected in tape) == result["visible"]
        assert (question(tape) == typed["question"]) == result["full"]
        pick = good = None
        if "reference" in test:
            ref = test["reference"]
            i, j = ref["left"], ref["right"]
            assert ref["question"] == question(tape) and ref["title"] == question(tape[i:j])
            assert test["original"] == question(crop[i:j])
            assert (tape[i:j] == [expected]) == result["right_title"]
            pick = j == i + 1 and i in pos
            good = pick and tape[i] == expected
        out[arm] = dict(
            correct=int(yes),
            selected=int(bool(pick)),
            complete_path=int(bool(yes and good)),
            other_path=int(bool(yes and not good)),
        )
    return out


def sites(pin, report):
    freeze = report["freeze"]
    meta = read(emit.SEAL)
    assert sha(emit.SEAL) == freeze and sha(score.RESULT) == pin
    panel = data.panel
    known = read(panel.REPORT)
    assert sha(panel.KEY) == known["protected"]
    labels = read(panel.KEY)
    roster = read(panel.ASK)
    assert sha(panel.ASK) == known["sources"]
    archive = read(score.prior.NOTE)
    assert sha(score.prior.NOTE) == score.OLD
    past = list(load_rows(score.prior.ROWS, archive["visits"]))
    layer = BookInput("trained")
    file = ROOT / "models/glyph-stream/tiles/manifest.json"
    assert sha(file) == TILES
    abc = read(file)["alphabet"]
    glyphs = [g.digest for j in range(0, len(abc), 4096) for g in layer.stream(abc[j : j + 4096]).cells]
    assert question(glyphs) == meta["reference"]
    fonts = {f: ImageFont.truetype(path, 32, index=2) for f, path in data.FONTS.items()}
    n = 0
    for (m, face, d, png), r, g in zip(
        data.sources(meta["bindings"]["source"]),
        emit.authenticated(freeze),
        load_rows(score.GRADES, report["grades"]),
        strict=True,
    ):
        j = n // 2
        assert all(r[k] == g[k] == v for k, v in m.items())
        assert r["src"] == g["src"] == d and r["face"] == g["face"] == face
        assert m["example"] == j and r["language"] == (j % 4) // 2
        n += 1
        q = roster[j]["question"]
        label = labels[j // 4]
        g["target_sha"] = label["record"]
        assert g["typed"] == (past[j]["visit"]["record"] == g["target_sha"])
        pixels = Image.open(BytesIO(png)).convert("RGBA")
        image = 255 - np.asarray(pixels.convert("L"))
        mark, elig = isolate(q, label["head"], fonts[face], image)
        expected = layer.stream(label["head"]).cells[0].digest
        entry = dict(example=j, index=j // 4, language=r["language"], face=face, src=d, location=elig)
        for name in ("phase", "rate"):
            entry[name] = inspect(name, r, mark, g, past[j], pixels, glyphs, expected)
        if n % 256 == 0:
            print("rebuilt", n, flush=True)
        yield entry
    assert n == 2048


def summary(rows, mode, actual):
    units = defaultdict(list)
    counts = Counter()
    ratios = []
    paths = defaultdict(set)
    for r in rows:
        c = r[mode]
        x, y = c["raw"]["correct"], c["working"]["correct"]
        units[r["index"]].append(y - x)
        counts[r["location"]] += 1
        counts["raw"] += x
        counts["working"] += y
        counts["gain"] += max(0, y - x)
        counts["loss"] += max(0, x - y)
        counts["both"] += min(x, y)
        if r["location"] == "clear":
            ratios.append(c["best"]["iou"] if c["best"] else 0.0)
        events = dict(
            clear=r["location"] == "clear",
            clean=bool(c["clean"]),
            solved=bool(c["readable"]),
            selected=c["working"]["selected"],
            raw_selected=c["raw"]["selected"],
            complete=c["working"]["complete_path"],
            other=c["working"]["other_path"],
        )
        for k, valid in events.items():
            if valid:
                paths[k].add(r["index"])
                if k != "clear":
                    counts[k] += 1
    assert (
        len(rows) == 512
        and sorted(units) == list(range(256))
        and all(len(u) == 2 for u in units.values())
    )
    assert all(counts[k] == actual[k] for k in ("gain", "loss", "both"))
    assert all(counts[k] == actual[k]["correct"] for k in ("raw", "working"))
    pairs = np.array([sum(v) for v in units.values()], dtype="i8")
    rng = np.random.Generator(np.random.PCG64(8125238))
    draw = rng.choice(pairs, size=(10000, len(units)), replace=True).sum(1) / len(rows)
    ci = np.percentile(draw, [2.5, 97.5])
    assert np.allclose(ci, actual["ci"], atol=1e-15, rtol=0)
    ok = bool(ci[0] > 0 and counts["working"] >= 384)
    assert ok == actual["passed"]
    return dict(
        observations=counts,
        families={k: len(v) for k, v in paths.items()},
        ink_iou_median=float(np.median(ratios)) if ratios else None,
        ci=ci.tolist(),
        passed=ok,
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert sha(NOTE.parent / "diagnostic.md") == PLAN and sha(score.RESULT) == pin and not NOTE.exists()
    primary = read(score.RESULT)
    sig = save_rows(SITE, sites(pin, primary))
    rows = list(load_rows(SITE, sig))
    book = {
        m: {
            f: {
                lang: summary(
                    [r for r in rows if r["face"] == f and r["language"] == j],
                    m,
                    primary["by_view"][m][f][lang],
                )
                for j, lang in enumerate(("en", "zh"))
            }
            for f in data.FONTS
        }
        for m in emit.MODES
    }
    decision = all(row["passed"] for f in book["phase"].values() for row in f.values())
    assert decision == primary["eligible"]
    cost = receipt(cg, t)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        NOTE,
        dict(
            result=pin,
            protocol=PLAN,
            script=sha(__file__),
            private=sig,
            rows=len(rows),
            paths=book,
            eligible=decision,
            cost=cost,
        ),
    )
    print("checked", sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
