"""Draw a new comparison exclusively from the training volume of the first inventory."""

import hashlib
from pathlib import Path
import sys
import time
import fitz
import numpy as np
from PIL import Image, ImageDraw
from research.stream_legend import sha, read, write
from research.stream_entry_inventory import PRIVATE, PUBLIC, BOOKS, PARTS, donors, PANEL, PRIOR, source
from research.emit_stream_inline import cpu, receipt

SUBSET = PRIVATE / "internal"
RESERVE = PUBLIC / "internal.json"
PLAN = PUBLIC / "internal.md"


def digest(b, n):
    return hashlib.sha256(f"visual-entry-20261213/{b}/{n}".encode()).hexdigest()


def take(pages):
    group = {}
    for b in BOOKS:
        ns = sorted((p["page"] for p in pages if p["book"] == b), key=lambda n: digest(b, n))
        k = len(ns) * 15 // 100
        for j, n in enumerate(ns):
            group[b, n] = "test" if j < k else "dev" if j < 2 * k else "fit"
    material = {s: [] for s in PARTS}
    used = set()
    for s in PARTS:
        for p in pages:
            if group[p["book"], p["page"]] != s:
                continue
            here = []
            for r in p["rows"]:
                if s == "fit" or r["word"] not in used:
                    here.append(r.copy())
                used.add(r["word"])
            if len(here) >= 2:
                material[s].append({**p, "rows": here})
        if s != "fit":
            donors(material[s])
    return material


def cache(page):
    return PRIVATE / "fit" / (page["book"] + f"-{page['page']}.npy")


def reserve(pin, policy):
    start = time.perf_counter()
    cg = cpu()
    inventory = PUBLIC / "inventory.json"
    assert sha(inventory) == pin and sha(PLAN) == policy and not RESERVE.exists()
    inv = read(inventory)
    assert not inv["qualified"] and sha(PRIVATE / "fit.json") == inv["ledgers"]["fit"]
    assert sha(PRIOR) == inv["old_panel"]
    earlier = read(PRIOR)
    old = set()
    for s in ("dev", "test"):
        f = PANEL / (s + ".json")
        assert sha(f) == earlier[s]["ledger"]
        old.update((x["group"], x["loc"]["page"]) for x in read(f) if x["group"] in BOOKS)
    data = take(read(PRIVATE / "fit.json"))
    overlaps = {}
    seen = {}
    counts = {}
    review = []
    for s, pages in data.items():
        for name, keys in [
            ("head", {r["word"] for p in pages for r in p["rows"]}),
            ("page_pixels", {p["pixels"] for p in pages}),
            ("row_pixels", {r["heading"] for p in pages for r in p["rows"]}),
        ]:
            overlaps[s + "_" + name] = len(seen.setdefault(name, set()) & keys)
            seen[name].update(keys)
        counts[s] = {}
        for book in BOOKS:
            assert sha(source(book)) == inv["inputs"][book]
            selected = [p for p in pages if p["book"] == book]
            cases = [r for p in selected for r in p["rows"]]
            counts[s][book] = dict(
                pages=len(selected),
                requests=len(cases),
                old_pages=sum((book, p["page"]) in old for p in selected),
                no_donor=0 if s == "fit" else sum(not r.get("missing") for r in cases),
                unique=len({r["word"] for r in cases}),
            )
            if not selected:
                continue
            p = selected[0]
            with fitz.open(source(book)) as pdf:
                pg = pdf.load_page(p["page"] - 1)
                m = 1600 / pg.rect.width
                pix = pg.get_pixmap(colorspace=fitz.csGRAY, matrix=fitz.Matrix(m, m))
                a = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            assert (
                hashlib.sha256(f"{a.width},{a.height}:".encode() + a.tobytes()).hexdigest()
                == p["pixels"]
            )
            assert np.array_equal(
                np.load(cache(p), allow_pickle=False),
                np.array(a.resize((640, 1024), Image.Resampling.LANCZOS)),
            )
            shown = a.convert("RGB")
            pen = ImageDraw.Draw(shown)
            for r in p["rows"]:
                for k, c, v in [("left", "blue", "heading"), ("right", "green", "answer")]:
                    xy = [int(x * y) for x, y in zip(r[k], a.size * 2, strict=True)]
                    t = a.crop(xy)
                    assert (
                        hashlib.sha256(f"{t.width},{t.height}:".encode() + t.tobytes()).hexdigest()
                        == r[v]
                    )
                    pen.rectangle(xy, outline=c, width=4)
            shown.thumbnail((440, 710))
            folder = SUBSET / "review"
            folder.mkdir(parents=True, exist_ok=True)
            dst = folder / (s + "-" + book + ".png")
            shown.save(dst)
            review.append(dict(split=s, book=book, view=sha(dst)))
        write(SUBSET / (s + ".json"), pages)
    gates = dict(
        no_leak=not any(overlaps.values()),
        training=len(data["fit"]) >= 200,
        held=all(
            c["requests"] >= 40 and c["pages"] >= 8 for s in ("dev", "test") for c in counts[s].values()
        ),
        controls=all(
            not c["no_donor"] and not c["old_pages"] for r in counts.values() for c in r.values()
        ),
    )
    final = dict(
        inventory=pin,
        source=sha(Path(__file__)),
        policy=policy,
        counts=counts,
        duplicate=overlaps,
        gates=gates,
        eligible=all(gates.values()),
        ledgers={s: sha(SUBSET / (s + ".json")) for s in PARTS},
        review=review,
        cost=receipt(cg, start),
    )
    write(RESERVE, final)
    print(gates, flush=True)


if __name__ == "__main__":
    reserve(*sys.argv[1:])
