"""Join locations only after every command has its own retained outcome."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from time import perf_counter
from statistics import median
import json
import os
import sys

from PIL import Image
import numpy as np
from scipy.optimize import linear_sum_assignment

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from equisymbol.visible_reply import Carrier
from .browser import information
from .nhc import sha, dump, checked, ROOT, PUBLIC
from .nhc_panel import sources, clean, marks, VIEWS
from .nhc_read import RUN, PANEL, check_panel, calls


def align(actual, reference):
    """Maximum cardinality then minimum sum of squared distances in print coordinates."""
    if not len(actual) or not len(reference):
        return []
    loc = np.asarray(actual, np.float64)
    rect = np.asarray(reference, np.float64)
    truth = (rect[:, :2] + rect[:, 2:]) / 2
    delta = loc[:, None, :] - truth[None, :, :]
    radius = (rect[:, 2:] - rect[:, :2]) / 2 + (rect[:, 3:] - rect[:, 1:2]) / 4
    ok = np.all(np.abs(delta) <= radius[None, :, :], axis=-1)
    cost = (delta**2).sum(-1)
    # Every assignment contains min(m,n) terms. Even their largest possible
    # valid sum is cheaper than one more invalid pair.
    M = (float(cost.max()) + 1) * (min(cost.shape) + 1)
    r, c = linear_sum_assignment(np.where(ok, cost, M))
    return [(int(i), int(j)) for i, j in zip(r, c) if ok[i, j]]


def recovered(meta, folder, name):
    entry = meta["strips"][name]
    raw = checked(folder / (name + ".eqg"), entry["packet"])
    cell = Carrier.receive(lexicon(), raw)
    tags = None if cell.unidentified else "".join(cell.characters)
    assert tags == entry["text"] and cell.corrections == 0
    assert len(cell.ink) == entry["marks"] == len(entry["boxes"])
    assert len(cell.unidentified) == entry["unidentified"]
    painted = checked(folder / (name + ".png"), entry["png"])
    with Image.open(BytesIO(painted)) as f:
        image = f.convert("RGBA")
    for glyph, box in zip(cell.ink.cells, entry["boxes"], strict=True):
        x, y, r, b = box
        assert 0 <= x < r <= image.width and 0 <= y < b <= image.height
        assert image.crop(box).tobytes() == glyph.rgba and (
            glyph.width,
            glyph.height,
        ) == (r - x, b - y)
    if "framed" in entry:
        assert (
            Folio.read(checked(folder / (name + "-framed.png"), entry["framed"]))
            == cell.ink
        )
    return cell, image


def authenticated(app):
    release = json.loads(checked(PUBLIC / "applications.json", app))
    assert release["panel"] == PANEL and release["attempts"] == 104
    assert all(sha(Path(f)) == h for f, h in release["inputs"].items())
    items = json.loads(checked(RUN / "calls.json", release["calls"]))
    assert len(items) == 104
    output = []
    # Check all records before touching the answer keys.
    for row, (request, _, _) in zip(items, calls(), strict=True):
        assert all(request[k] == row[k] for k in request)
        if row["error"]:
            assert row["folder"] is None
            output.append((row, None))
            continue
        folder = RUN / row["folder"]
        assert folder.name == row["view"] + "-" + row["id"]
        meta = json.loads(checked(folder / "record.json", row["packet"]))
        assert all(sha(folder / f) == h for f, h in meta["files"].items())
        assert meta["release"] == release["model"] and meta["reader"] == "printed"
        assert not meta["used_previous"] and meta["native"]
        output.append((row, meta))
    return release, output


def located(row, meta, key):
    directory = RUN / row["folder"]
    for name in meta["strips"]:
        if name not in ("page", "answer", "original"):
            recovered(meta, directory, name)
    page, photo = recovered(meta, directory, "page")
    ans, _ = recovered(meta, directory, "answer")
    if row["view"] != "type":
        raw = checked(ROOT / (str(row["source"]) + ".png"), row["page"])
        with Image.open(BytesIO(raw)) as img:
            assert (
                photo.size == img.size
                and photo.tobytes() == img.convert("RGBA").tobytes()
            )
    m = meta["strips"]["answer"]
    right = m["text"] is not None and clean(m["text"]) == clean(key["text"])
    result = dict(
        exact=right,
        quote=False,
        located=False,
        hit=False,
        action=meta["action"],
        pairs=[],
        precision=0.0,
        recall=0.0,
        page_marks=len(page.ink),
        text=m["text"],
        answer=m["packet"],
        image=m["png"],
    )
    if meta["action"] != "quote":
        assert not any(p["kind"] == "quote" for p in meta["locations"])
        return result
    (span,) = [z for z in meta["locations"] if z["kind"] == "quote"]
    a, b = span["start"], span["stop"]
    observed = (
        recovered(meta, directory, "original")[0]
        if "original" in meta["strips"]
        else ans
    )
    assert 0 <= a < b <= len(page.ink)
    assert page.ink.cells[a:b] == observed.ink.cells and len(observed.ink) == len(
        ans.ink
    )
    result.update(quote=True, start=a, stop=b)
    if row["view"] not in ("page", "both"):
        return result
    # Use proposed spaces rather than counting every white rectangle.
    pos = [i for i, s in enumerate(ans.characters) if s is None or not s.isspace()]
    observed = []
    for i in pos:
        x, y, r, h = meta["strips"]["page"]["boxes"][i + a]
        observed.append(((x + r) / 2, (y + h) / 2))
    pairs = align(observed, key["boxes"])
    found = len(pairs)
    good = bool(
        found and 5 * found >= 4 * len(pos) and 5 * found >= 4 * len(key["boxes"])
    )
    result.update(
        precision=found / max(len(pos), 1),
        recall=found / len(key["boxes"]),
        count=len(pos),
        reference=len(key["boxes"]),
        pairs=pairs,
        located=good,
        hit=good and right,
    )
    return result


def summarize(outcomes):
    summary = {}
    for v in VIEWS:
        rows = [r for r in outcomes if r["view"] == v]
        numbers = {
            k: sum(x[k] for x in rows) for k in ["exact", "quote", "located", "hit"]
        }
        assert len(rows) == 26
        for k in ("exact", "hit"):
            numbers["double_" + k] = sum(
                x[k] and y[k] for x, y in zip(rows[::2], rows[1::2], strict=True)
            )
        summary[v] = dict(
            **numbers,
            seconds=sum(x["seconds"] for x in rows),
            median=median(x["seconds"] for x in rows),
            failed=sum(x["folder"] is None for x in rows),
        )
    delta = np.asarray(
        [[r["exact"] for r in outcomes if r["view"] == v] for v in ("both", "other")],
        np.int64,
    )
    effect = (delta[0] - delta[1]).reshape(13, 2).mean(1)
    draws = np.random.Generator(np.random.PCG64(30270179)).integers(
        13, size=(10000, 13)
    )
    lo, hi = np.quantile(effect[draws].mean(1), [0.025, 0.975])
    main = summary["both"]
    checks = dict(
        half=main["hit"] >= 13,
        pair=main["double_hit"] > 0,
        evidence=bool(lo > 0),
        integrity=True,
    )
    return dict(
        table=summary,
        paired=dict(estimate=float(effect.mean()), interval=[float(lo), float(hi)]),
        checks=checks,
        qualified=all(checks.values()),
    )


def main(app):
    assert __debug__
    t = perf_counter()
    release, output = authenticated(app)
    survey = check_panel()
    refs = json.loads(checked(ROOT / "keys.json", survey["reference"]))
    assert len(refs) == 26
    corpus = sources()
    for k, x in zip(refs, survey["questions"], strict=True):
        d = corpus[x["report"] - 1]
        cells = json.loads(checked(ROOT / (str(d["i"]) + ".json"), d["material"]))[
            "cells"
        ]
        assert k == dict(id=x["id"], **marks(cells, k["text"]))
        assert x["address"] == sha(
            json.dumps(marks(cells, k["text"]), sort_keys=True).encode()
        )
    archive = []
    for j, (row, meta) in enumerate(output):
        key = refs[j % len(refs)]
        assert row["id"] == key["id"]
        result = (
            located(row, meta, key)
            if meta
            else dict(exact=False, hit=False, located=False, quote=False)
        )
        archive.append(dict(**row, **result))
    assert len(archive) == 104
    sha_out = dump(ROOT / "judgments.json", archive)
    stats = summarize(archive)
    selected = {
        tag: next(
            (x["id"] for x in archive if x["view"] == "both" and x["hit"] == hit), None
        )
        for tag, hit in [("success", True), ("failure", False)]
    }
    digest = dump(
        PUBLIC / "reports-result.json",
        dict(
            **stats,
            reader=release["model"],
            applications=app,
            program=sha(Path(__file__)),
            rows=sha_out,
            cases=selected,
            verified=True,
            seconds=perf_counter() - t,
            resources=information(os.getpid()),
        ),
    )
    print(stats["table"]["both"], selected, digest)


if __name__ == "__main__":
    main(*sys.argv[1:])
