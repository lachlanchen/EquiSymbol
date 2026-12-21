"""Verify every physical intervention from original files and replay every answer."""

from collections import Counter
from hashlib import sha256
from struct import pack
from zipfile import ZipFile
import sys
import numpy as np
import torch
import cv2
from equisymbol.visual_dialogue import paper_view, sheet
from research.visual_dialogue import responses
from research.follow_ink import project
from . import study as s


def rgb(plane):
    h, w, d = plane.shape
    if d != 3 or plane.dtype != np.uint8:
        raise TypeError("Expected RGB")
    return sha256(pack("<II", w, h) + plane.tobytes()).hexdigest()


def geometry(a, b):
    def area(r):
        return 0 if r is None else (r[2] - r[0]) * (r[3] - r[1])

    overlap = (
        a is not None
        and b is not None
        and all(min(a[k + 2], b[k + 2]) > max(a[k], b[k]) for k in (0, 1))
    )
    return dict(
        missing=int(a is None) + int(b is None),
        equal=int(a == b),
        overlap=int(overlap),
        unequal_area=int(area(a) != area(b)),
    )


def audit(pixels, pair, views, calls):
    height, width = pixels.shape[:2]
    if (height, width) != (32 * pair[0]["grid"][0], 32 * pair[0]["grid"][1]) or rgb(
        pixels
    ) != pair[0]["visual"]:
        raise ValueError("Incorrect initial grid")
    lookup = {}
    for ix, call in enumerate(calls):
        key = call["visual"], call["question"]
        if (
            key in lookup
            or key[1] not in s.KEYS
            or call["prompt"] != s.c.digest(s.paper.QUESTIONS[key[1]])
        ):
            raise ValueError("Wrong, duplicate or unregistered question")
        if call["grid"] != pair[0]["grid"] or call["limit"] != 64:
            raise ValueError("Different sample grid or generation limit")
        lookup[key] = ix
    seen = set()
    counts = {}
    if len(views) != 4:
        raise ValueError("Expected four masks")
    for j, arm in enumerate(s.ARMS):
        boxes = []
        same = []
        for k, q in enumerate(pair):
            row = views[2 * j + k]
            obs = q["regions"][arm]
            box = None if obs is None else obs["box"]
            boxes.append(box)
            copy = pixels.copy()
            if box is not None:
                x, y, r, b = box
                if not (0 <= x < r <= width and 0 <= y < b <= height):
                    raise ValueError("Unsafe coordinates")
                copy[y:b, x:r, :] = 255
            pin = rgb(copy)
            same.append(pin)
            expected = [lookup.get((pin, key), -1) for key in s.KEYS]
            if -1 in expected or row != dict(
                arm=arm, owner=q["id"], box=box, visual=pin, indices=expected
            ):
                raise ValueError("Incorrect page or assignment")
            seen.update(expected)
        counts[arm] = dict(
            **geometry(*boxes),
            same_rgb=int(same[0] == same[1]),
            identity=same.count(pair[0]["visual"]),
        )
    if seen != set(range(len(calls))):
        raise ValueError("Unused call")
    return counts


def run(pin):
    tick = s.start("freeze")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    info = s.receipt("read", pin)
    _, a, b = s.bind(info["observer"], info["original"], info["release"])
    pins = s.c.pins(
        [
            *s.sources(),
            s.ROOT / "verify.py",
            s.ROOT / "read.py",
            s.E / "read.json",
            s.f.R / "project.py",
            s.f.M / "sheet.py",
            s.f.M / "paper_view.py",
        ]
    )
    proc = project.processor()
    counts = Counter()
    arms = {k: Counter() for k in s.ARMS}
    seen = set()
    paths = Counter()
    with ZipFile(s.D / s.FILES[1]) as z:
        for (i, page, pair), (entry, data), r in zip(
            s.pages(a, b), s.paper.originals(), s.rows(info), strict=True
        ):
            if (
                r["i"] != i
                or r["source"] != entry["blob"]
                or r["visual"] != pair[0]["visual"]
            ):
                raise ValueError("Page order or source discrepancy")
            plane = np.asarray(sheet.compact(proc, paper_view.decode(data), 768))
            if not np.array_equal(plane, np.asarray(page)):
                raise ValueError("Wrong initial stream")
            calls = r["calls"]
            report = audit(plane, pair, r["views"], calls)
            for k, d in report.items():
                arms[k].update(d)
            counts.update(pages=1, logical=8, physical=len(calls))
            for call in calls:
                result = responses.replay(z, call, seen)
                counts["decisions"] += len(result.feedback)
                paths[result.stop] += 1
        if sorted(z.namelist()) != sorted(h + ".eqg" for h in seen):
            raise ValueError("Unaccounted output marks")
    counts["packets"] = len(seen)
    if counts["logical"] != 2864 or counts != info["counts"]:
        raise ValueError("Wrong active cohort")
    s.save(
        "freeze",
        tick,
        pins,
        read=pin,
        observer=info["observer"],
        original=info["original"],
        release=info["release"],
        counts=counts,
        geometry=arms,
        physical_stops=paths,
        passed=True,
    )
    print(dict(counts), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
