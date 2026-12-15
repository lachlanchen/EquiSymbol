"""Independent scalar projection and original-camera check, on FIT leaves alone."""

from collections import Counter
from pathlib import Path
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw
from radial.ilm import paper, spacing
from research import ilm_biography_data as source, ilm_biography_optics as opt
from research.ilm_biography_data import sha, check, unpack, write
from research.ilm_book_addresses import digest

OUT = source.HOME / "geometry.json"
PRIVATE = opt.FOLDER / "review.png"


def scalar(boxes, lines, ref, cells, extras):
    x, y, u, v = ref
    centre = (y + v) / 2
    high = -1
    best = -1
    hit = False
    for i, (a, b, c, d) in enumerate(boxes):
        # Visit each candidate in source order. No array projection or vector argmax.
        for j in range(i, min(i + 32, len(lines))):
            if lines[i] != lines[j]:
                break
            xmin, t, r, m = boxes[j]
            a = min(xmin, a)
            b = min(t, b)
            c = max(r, c)
            d = max(m, d)
            if centre < b or centre >= d:
                continue
            w = min(u, c) - max(x, a)
            if w <= 0:
                continue
            inter = w * (min(v, d) - max(y, b))
            area = inter / ((u - x) * (v - y) + (c - a) * (d - b) - inter)
            if area > high:
                best = i * 32 + j - i
                high = area
                hit = area >= 0.5 and 2 * w >= u - x + c - a - w
    selected = selection(boxes, best)

    def contains(x, y):
        return any(a <= x < c and b <= y < d for a, b, c, d in selected)

    covered = sum(contains((xmin + r) / 2, (t + b) / 2) for xmin, t, r, b in cells)
    return dict(
        index=best,
        hit=int(hit),
        covered=covered,
        total=len(cells),
        other=sum(contains(*z) for z in extras),
        iou=max(0.0, high),
    )


def selection(boxes, ix):
    if ix < 0:
        return []
    i, n = divmod(ix, 32)
    return boxes[i : i + n + 1]


def extras(page, entry, chars):
    i, k = entry["line"]
    seq = [ch for s in chars[i]["lines"][k]["spans"] for ch in s["chars"]]
    a, b = entry["year_offsets"]
    check("".join(ch["c"] for ch in seq[a:b]) == entry["answer"], "independent publisher address")
    for j, ch in enumerate(seq):
        if a <= j < b or ch.get("synthetic") or ch["c"].isspace():
            continue
        rect = fitz.Rect(ch["bbox"]) * page.rotation_matrix
        if not rect.is_empty:
            yield (
                (rect.x0 + rect.x1) * 800 / page.rect.width,
                (rect.y0 + rect.y1) * 800 / page.rect.width,
            )


def photo(page):
    pix = page.get_pixmap(
        dpi=None,
        matrix=fitz.Matrix(1600 / page.rect.width, 1600 / page.rect.width),
        colorspace=fitz.csGRAY,
        alpha=False,
    )
    return Image.frombytes("L", (pix.width, pix.height), pix.samples).convert("RGBA")


def views(page):
    try:
        base = paper.scan_image(page)
    except ValueError as e:
        base = str(e)
    try:
        alt = spacing.analyze(page).layout
    except ValueError as e:
        alt = str(e)
    return base, alt


def one(view, tag):
    index = int(tag.endswith("rate"))
    return [(i, list(b)) for i, pair in enumerate(view.bands) for b in pair[index]]


def sample(doc, items, best):
    canvas = Image.new("RGB", (900, 8 * 128), "#efefef")
    rows = []
    for k, (label, entry, leaf, loc, filename) in enumerate(items):
        page = doc[leaf - 1]
        im = photo(page).convert("RGB")
        with np.load(opt.FOLDER / (str(leaf) + ".npz"), allow_pickle=False) as f:
            allboxes = f[filename + "-boxes"].tolist() if filename != "empty" else []
        row = Image.new("RGB", (900, 126), "white")
        d = ImageDraw.Draw(row)
        d.text(
            (6, 2),
            f"{label}, {k+1} | page {leaf} | {best} | heading {loc['heading']['iou']:.3f} | year {loc['date']['iou']:.3f}",
            fill="#202020",
        )
        rects = [entry[tag + "_box"] for tag in ("heading", "date")]
        bounds = (
            int(min(z[0] for z in rects)) - 20,
            int(min(z[1] for z in rects)) - 22,
            int(max(z[2] for z in rects)) + 60,
            int(max(z[3] for z in rects)) + 22,
        )
        for y, paint in [(18, False), (71, True)]:
            re = im.crop(bounds)
            if paint:
                painter = ImageDraw.Draw(re)

                def mark(box, color):
                    a, b, c, f = box
                    painter.rectangle(
                        (a - bounds[0], b - bounds[1], c - bounds[0] - 1, f - bounds[1] - 1),
                        outline=color,
                        width=1,
                    )

                for tag in ("heading", "date"):
                    mark(entry[tag + "_box"], "#0042da")
                    for box in selection(allboxes, loc[tag]["index"]):
                        mark(box, "#c84317")
            re.thumbnail((886, 52), Image.Resampling.LANCZOS)
            row.paste(re, (6, y))
        canvas.paste(row, (0, k * 128))
        rows.append(
            dict(category=label, page=leaf, entry=entry["id"], heading=loc["heading"], date=loc["date"])
        )
    canvas.crop((0, 0, 900, 128 * len(items))).save(PRIVATE)
    return dict(image=sha(PRIVATE), rows=rows)


def count(ledger):
    counts = {name: Counter() for name in opt.TAGS}
    for row in ledger:
        for name, stamp in row["cameras"].items():
            st = row["states"][stamp]
            q = counts[name]
            q.update(pages=1, missing=int(st["cells"] == 0), cells=st["cells"])
            for r in st["locations"]:
                a, d = r["heading"], r["date"]
                u = a["covered"] == a["total"]
                w = d["covered"] == d["total"] == 4
                z = w and d["other"] == 0
                pair = a["hit"] and d["hit"]
                q.update(
                    entries=1,
                    heading=a["hit"],
                    date=d["hit"],
                    joint=pair,
                    complete_heading=int(u),
                    complete_date=int(w),
                    complete_both=int(u and w),
                    clean_date=int(z),
                    clean_and_joint=int(z and pair),
                    dates_with_extra=int(d["other"] > 0),
                )
    qualified = {
        name: r["joint"] / r["entries"] >= 0.80
        and r["complete_date"] / r["entries"] >= 0.75
        and r["clean_date"] / r["entries"] >= 0.60
        for name, r in counts.items()
    }
    order = sorted((n for n, b in qualified.items() if b), key=lambda n: -counts[n]["joint"])
    return counts, dict(thresholds=qualified, choice=order[0] if order else None)


def run(pin):
    t = opt.begin()
    receipt = opt.verified(pin)
    rows = list(unpack(opt.RETURNS))
    ct, selection = count(rows)
    check(ct == receipt["counts"] and selection == receipt["decision"], "whole FIT totals")
    choice = selection["choice"] or max(ct, key=lambda name: ct[name]["joint"])
    good = []
    bad = []
    visits = 0
    locations = 0
    requests = 0
    tags = 0
    layouts = 0
    with fitz.open(source.BOOK) as doc:
        for j, (query, result) in enumerate(
            zip(source.inputs(receipt["bindings"]["data"], "fit", training=True), rows, strict=True)
        ):
            leaf = query["page"]
            file = opt.FOLDER / (str(leaf) + ".npz")
            check(leaf == result["page"] and sha(file) == result["address"], "physical cache")
            stamp = result["cameras"][choice]
            for entry, loc in zip(query["entries"], result["states"][stamp]["locations"], strict=True):
                check(entry["id"] == loc["id"], "source order")
                yes = loc["heading"]["hit"] and loc["date"]["hit"]
                dest = good if yes else bad
                if len(dest) < 4:
                    dest.append(("joint" if yes else "miss", entry, leaf, loc, stamp))
            if j >= 24:
                continue
            visits += 1
            page = doc[leaf - 1]
            image = photo(page)
            check(digest(image.tobytes()) == result["pixels"], "independent rendering")
            base, alt = views(image)
            chars = page.get_text("rawdict", flags=0)["blocks"]
            examined = set()
            with np.load(file, allow_pickle=False) as data:
                for name in opt.TAGS:
                    frame = alt if name.startswith("adjusted") else base
                    s = result["cameras"][name]
                    tags += 1
                    if s != "empty":
                        check(not isinstance(frame, str), "dropped FIT page")
                        arr = data[s + "-boxes"]
                        lines = data[s + "-lines"]
                        check(digest(arr.tobytes() + lines.tobytes()) == s, "grid stamp")
                        boxes = arr.tolist()
                        line = lines.tolist()
                        check(one(frame, name) == list(zip(line, boxes)), "all original cuts")
                    else:
                        check(isinstance(frame, str) or not one(frame, name), "missing")
                        boxes = line = []
                    if s in examined:
                        continue
                    examined.add(s)
                    layouts += 1
                    for entry, witness in zip(
                        query["entries"], result["states"][s]["locations"], strict=True
                    ):
                        requests += 1
                        for kind in ("heading", "date"):
                            off = list(extras(page, entry, chars)) if kind == "date" else []
                            actual = scalar(
                                boxes, line, entry[kind + "_box"], entry[kind + "_cells"], off
                            )
                            orig = dict(witness[kind])
                            check(
                                abs(orig.pop("iou") - actual.pop("iou")) < 1e-12 and orig == actual,
                                "enumerated projection",
                            )
                            locations += 1
        samples = sample(doc, good + bad, choice)
    check(visits == 24 and tags == 96, "prefix")
    write(
        OUT,
        dict(
            original=pin,
            implementation=sha(Path(__file__)),
            counts=ct,
            decision=selection,
            views=tags,
            layouts=layouts,
            requests=requests,
            locations=locations,
            review=samples,
            cost=opt.cost(t, 900),
        ),
    )
    print(sha(OUT), locations)


if __name__ == "__main__":
    run(*sys.argv[1:])
