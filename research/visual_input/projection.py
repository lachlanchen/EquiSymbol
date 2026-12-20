"""Compare the actual model inputs for an ordinary question, its stream and its photo."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import statistics
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import torch

from equisymbol.visual_dialogue import reading as r, ink, prompt, session, layout
from radial.ilm.tokens import Pieces, vocabulary, partner_bytes
from research.visual_retention import selection as s
from research.visual_dialogue import common as c, device

E = c.BASE / "visual-input"
W = c.HOME / "visual-input"
R = Path("research/visual_input")
OUT = E / "projection.json"
LOG = W / "projection.jsonl.gz"
LEX = ("text", "native", "qwen", "eqg")
IM = ("image", "positioned")
FILES = (
    "reading.py",
    "layout.py",
    "session.py",
    "exchange.py",
    "ink.py",
    "surface.py",
    "prompt.py",
    "runtime.py",
)
INPUTS = (
    "radial/ilm/tokens.py",
    "radial/stream_folio.py",
    "radial/stream_raster.py",
    "radial/stream_actions.py",
    "radial/stream_tape.py",
    "radial/stream_exchange.py",
    "equisymbol/read.py",
    "equisymbol/visible_reply.py",
    "equisymbol/located.py",
    "equisymbol/scan_vision.py",
    "models/glyph-stream/bytes.json",
    "models/glyph-stream/tiles/manifest.json",
    "models/glyph-stream/tiles/palette.bin",
)


def pins(src, rule):
    return {
        **c.pins([R / "projection.py", *[c.M / name for name in FILES], *INPUTS]),
        str(E / "protocol.md"): rule,
        str(s.E / "sources.json"): src,
        str(layout.WEIGHT): layout.CHECKSUM,
    }


def describe(proc, visible, *, sight=False):
    request, typed = visible.question(proc.tokenizer, sight=sight)
    if not typed:
        request = session.show(proc, None, request, prompt.ASK)
    q = session.question(proc, None, request)
    return ("typed" if typed else "picture"), s.info(q)


def ids(text, kind):
    if kind == "native":
        return Pieces.native(vocabulary().encode(text))
    if kind == "qwen":
        return Pieces.partner(partner_bytes().encode(text))
    raise ValueError(kind)


def character_views(proc, text, views):
    lead = None
    packet = None
    spans = {}
    signatures = {}
    for kind in LEX:
        t = perf_counter()
        if kind == "eqg":
            visible = r.restore(packet)
        else:
            visible = r.take(text if kind == "text" else ids(text, kind))
        key, p = describe(proc, visible)
        spans[kind] = perf_counter() - t
        if lead is None:
            lead = visible
            t = perf_counter()
            packet = lead.assets()
            spans["pack"] = perf_counter() - t
        assert visible == lead
        signatures[kind] = (key, p)
    assert all(pair == signatures["text"] for pair in signatures.values())
    route, facts = signatures["text"]
    spelling = lead.spelling()
    assert spelling == text
    status = lead.inspect()
    status.update(
        coverage=route,
        exact_prompt=views[route] == facts,
        source=lead.glyphs.fingerprint,
        packet=c.digest(packet["glyphs.eqg"]),
        size=len(packet["glyphs.eqg"]),
        positions=facts["n"],
        native_ids=len(ids(text, "native").parts),
        qwen_ids=len(ids(text, "qwen").parts),
    )
    return lead, status, spans


def pictured_views(proc, detector, raw, source, expected):
    before = ink.photo(raw)
    start = perf_counter()
    raster = r.take(raw, detector)
    view, facts = describe(proc, raster)
    end = perf_counter()
    payload = raster.assets()
    sent = perf_counter()
    rebuilt = r.restore(payload)
    view2, facts2 = describe(proc, rebuilt)
    received = perf_counter()
    view3, facts3 = describe(proc, source, sight=True)
    times = dict(
        image=end - start,
        pack_page=sent - end,
        positioned=received - sent,
        sight=perf_counter() - received,
    )
    assert view == view2 == view3 == "picture" and rebuilt == raster
    same = all(
        plane.size == before.size and plane.tobytes() == before.tobytes()
        for plane in (raster.picture(), rebuilt.picture(), source.picture())
    )
    return dict(
        image=ink.visual_hash(before),
        pixels=before.width * before.height,
        regions=len(raster.glyphs),
        source=raster.glyphs.fingerprint,
        strip=len(payload["words.eqg"]),
        raw=len(raw),
        size=sum(map(len, payload.values())),
        hashes={k: c.digest(v) for k, v in payload.items()},
        positions=facts["n"],
        same_ink=same,
        exact_prompt=facts == facts2 == facts3 == expected,
    ), times


def row(proc, detector, z, x):
    t = perf_counter()
    assert x["wording"] == c.digest(x["text"])
    source, line, spans = character_views(proc, x["text"], x["views"])
    photo = None
    if x["png"]:
        raw = z.read(x["png"] + ".png")
        assert c.digest(raw) == x["png"]
        photo, extra = pictured_views(
            proc, detector, raw, source, x["views"]["picture"]
        )
        assert x["visual"] == photo["image"]
        spans.update(extra)
    assert bool(photo) == bool(x["views"]["picture"])
    return dict(
        id=x["id"],
        i=x["i"],
        task=x["task"],
        question=x["wording"],
        line=line,
        photo=photo,
        ms={k: dt * 1000 for k, dt in spans.items()},
        elapsed_s=perf_counter() - t,
    )


def summarize(rows):
    times = Counter(k for x in rows for k in x["ms"])
    med = {
        k: statistics.median(x["ms"][k] for x in rows if k in x["ms"]) for k in times
    }
    lines = [x["line"] for x in rows]
    pictures = [x["photo"] for x in rows if x["photo"]]
    same = [x["line"] for x in rows if x["photo"]]

    def totals(items, keys):
        return {k: sum(x[k] for x in items) for k in keys.split()}

    typed = totals(
        lines, "cells size unknown escapes native_ids qwen_ids positions exact_prompt"
    )
    typed.update(
        paths=dict(Counter(r["coverage"] for r in lines)),
        requests=len(lines),
        with_escapes=sum(bool(r["escapes"]) for r in lines),
        shared_positions=sum(r["positions"] for r in same),
    )
    visual = totals(
        pictures, "pixels size strip raw regions positions same_ink exact_prompt"
    )
    visual.update(
        no_regions=sum(not p["regions"] for p in pictures), requests=len(pictures)
    )
    return dict(text=typed, picture=visual, median_ms=med)


def accepted(summary):
    t, p = summary["text"], summary["picture"]
    return bool(
        t["requests"] == t["exact_prompt"] == t["paths"].get("typed", 0)
        and t["unknown"] == 0
        and p["requests"] == p["same_ink"] == p["exact_prompt"]
    )


def run(src, rule):
    clock = c.start()
    if LOG.exists() or OUT.exists():
        raise FileExistsError(LOG)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    W.mkdir(parents=True, exist_ok=True)
    bind = pins(src, rule)
    c.verify(bind)
    cases, archive = s.restore(src)
    detector = layout.detector()
    proc = device.pp.processor()
    rows = []
    with ZipFile(archive) as z:
        for case in cases:
            rows.append(row(proc, detector, z, case))
            if not len(rows) % 100 or len(rows) == 1:
                print(
                    "projection",
                    len(rows),
                    round(c.cost(clock)["wall_s"], 2),
                    flush=True,
                )
    counts = summarize(rows)
    by = {task: summarize([r for r in rows if r["task"] == task]) for task in s.LIMIT}
    assert counts["text"]["requests"] == sum(s.COUNTS.values())
    assert counts["picture"]["requests"] == sum(x["png"] is not None for x in cases)
    c.verify(bind)
    data = dict(
        src=src,
        bindings=bind,
        total=counts,
        tasks=by,
        approved=accepted(counts),
        rows=c.rows(LOG, rows),
        cost=c.cost(clock),
    )
    print("projection", c.save(OUT, data), data["approved"], data["cost"], flush=True)


def closed(pin):
    a = c.read(OUT, pin)
    c.verify(a["bindings"])
    rows = list(c.consume(LOG, a["rows"]))
    assert a["total"] == summarize(rows) and a["approved"] == accepted(a["total"])
    return a, rows


if __name__ == "__main__":
    run(*sys.argv[1:])
