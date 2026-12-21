"""Make all decisions on all pages before opening the answer addresses."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import cv2
import torch
from PIL import Image
from equisymbol.visual_dialogue import ink_slots as layer, ink_context as ctx, ink
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from research.follow_ink import machine, project

from . import features, fit, compose
from .study import c, admission, publish, receive, R, E, MODEL, MODES, CONTEXT, CACHE

HEADS = {
    "frame": {"predict": "predict", "place": "place", "transfer": "prior"},
    "raw": {"appearance": "predict", "ordinary": "prior"},
}
ARMS = tuple(arm for names in HEADS.values() for arm in names)
OUT = CACHE / "returns"
FILES = ("choices.jsonl.gz", "pixels.zip", "vectors.f32")
BIND = (
    *features.USES,
    R / "features.py",
    R / "fit.py",
    R / "produce.py",
    "equisymbol/visible_reply.py",
    "radial/ilm/tokens.py",
    "radial/stream_exchange.py",
    "radial/stream_actions.py",
    "radial/stream_tape.py",
    "radial/stream_raster.py",
    "models/glyph-stream/bytes.json",
    E / "geometry.md",
    E / "detector.json",
    E / "fit.json",
    E / "sources.json",
    E / "cases.jsonl.gz",
)


def writers(fitter, detector, device):
    eye = layer.LineNet.restore(MODEL, detector["signature"]).to(device)
    heads = {
        k: ctx.restore(fit.FOLDER / (k + ".safetensors"), fitter["files"][k], device)
        for k in fit.MODES
    }
    prior, key = fit.transfer(device)
    if key != fitter["initial"]:
        raise ValueError("The transferable projection changed")
    return eye, dict(prior=prior, **heads)


def inputs(pin):
    src = receive("sources", pin)
    rows = compose.serving(pin, "questions")
    info = list(c.consume(E / "cases.jsonl.gz", src["cases"]))
    if not len(rows) == len(info) == src["n"] == 594:
        raise ValueError("Missing sources")
    for r, m in zip(rows, info, strict=True):
        if not (
            set(r)
            <= {
                "source",
                "lang",
                "collection",
                "key",
                "asks",
                "views",
                "article",
                "style",
            }
            and set(r["views"]) == set(MODES)
            and r["source"] in ("two", "four")
            and len(r["asks"]) == 2
            and all(isinstance(q, str) for q in r["asks"])
            and m
            == dict(
                source=r["source"],
                lang=r["lang"],
                collection=r["collection"],
                style=r["style"],
                article=r.get("article"),
                key=c.digest(r["key"]),
                images=r["views"],
                ask=list(map(c.digest, r["asks"])),
            )
        ):
            raise ValueError("Different question or image")
    return rows


def fetch(row, mode, data):
    old = row["source"] == "two"
    raw = compose.get(data[row["source"]], row["views"][mode], old=old)
    with Image.open(BytesIO(raw)) as im:
        if im.mode != "L":
            raise ValueError("Expected monochrome original")
        return im.copy()


def store(zipfile, b, ext):
    k = c.digest(b)
    name = k + "." + ext
    if name not in zipfile.NameToInfo:
        zipfile.writestr(ZipInfo(name), b)
    elif zipfile.read(name) != b:
        raise ArithmeticError("Duplicate address")
    return k


def packet(cells, out):
    carrier = Carrier.make(lexicon(), Folio(cells))
    eq = store(out, carrier.payload, "eqg")
    if not cells:
        return dict(eqg=eq, stop="abstain", png=None, ink=None, opaque=False)
    (cell,) = cells
    r = cell.original()
    return dict(
        eqg=eq,
        stop="complete",
        png=store(out, png(r), "png"),
        ink=compose.press.signature(layer.grey(r)),
        opaque=bool(carrier.unidentified),
    )


def choose_all(proc, trunk, heads, centers, view, kind, asks, packets, cache):
    queried = []
    if centers:
        page = ctx.Sheet.prepare(proc, view, centers)
    for i, ask in enumerate(asks):
        calls = {}
        s = machine.now()
        if centers:
            q, k, n = page.features(proc, trunk, ask)
        else:
            n = 0
        t = machine.now()
        for arm, source in HEADS[kind].items():
            j, lp = ctx.choose(heads[source], q, k) if centers else (None, [])
            calls[arm] = dict(pick=j, logs=lp, **packets[j])
        end = machine.now()
        fixed = None
        if centers and kind == "frame" and cache is not None:
            raw = (
                torch.cat([q, k], 1)
                .contiguous()
                .float()
                .cpu()
                .numpy()
                .astype("<f4", copy=False)
                .tobytes()
            )
            fixed = dict(offset=cache.tell(), digest=c.digest(raw))
            cache.write(raw)
        queried.append(
            dict(
                cache=fixed,
                question=i,
                ask=c.digest(ask),
                tokens=n,
                arms=calls,
                encode_s=t - s,
                choose_s=end - t,
            )
        )
    return queried


@torch.inference_mode()
def decide(image, mode, row, proc, trunk, eye, heads, out, cache=None):
    start = machine.now()
    picks = layer.locate(eye, image)
    cut = machine.now()
    meta = dict(
        source=row["views"][mode],
        dims=list(image.size),
        lines=[list(s.line) for s in picks],
        boxes=[list(s.box) for s in picks],
        scores=[s.score for s in picks],
        find_s=cut - start,
    )
    if mode == "plain":
        return meta
    sheet, centers = layer.frame(image, picks)
    raw = image.convert("RGB")
    strip = layer.glyphs(image, picks)
    packets = {j: packet((s,), out) for j, s in enumerate(strip.cells)}
    if not picks:
        packets[None] = packet((), out)
    meta.update(
        centers=centers,
        candidates=list(packets.values()) if picks else [],
        frame=store(out, png(sheet), "png"),
        pixel_ids=dict(frame=ink.visual_hash(sheet), raw=ink.visual_hash(raw)),
    )
    meta["views"] = {
        kind: choose_all(
            proc,
            trunk,
            heads,
            centers,
            sheet if kind == "frame" else raw,
            kind,
            row["asks"],
            packets,
            cache,
        )
        for kind in CONTEXT
    }
    meta["elapsed_s"] = machine.now() - start
    return meta


def produce(fitter, detector, source, out):
    rows = inputs(source)
    meta = {}
    stats = Counter()
    with compose.archive(source, "two") as old, compose.archive(
        source, "four.zip"
    ) as more, ZipFile(out / FILES[1], "x") as raw, (out / FILES[2]).open(
        "xb"
    ) as cache, machine.restore(meta) as trunk:
        db = dict(two=old, four=more)
        eye, heads = writers(fitter, detector, trunk.device)
        proc = project.processor()
        before = machine.now()

        def run():
            for i, row in enumerate(rows):
                methods = {}
                for k in MODES:
                    im = fetch(row, k, db)
                    methods[k] = decide(im, k, row, proc, trunk, eye, heads, raw, cache)
                    stats["images"] += 1
                    if k != "plain":
                        stats["arms"] += 2 * len(ARMS)
                        stats["calls"] += 2 * len(CONTEXT)
                        stats["prefixes"] += (
                            2 * len(CONTEXT) * int(bool(methods[k]["boxes"]))
                        )
                if not (i + 1) % 25:
                    print(
                        "pages",
                        i + 1,
                        stats["arms"],
                        round(machine.now() - before, 2),
                        flush=True,
                    )
                yield dict(
                    i=i,
                    key=c.digest(row["key"]),
                    source=row["source"],
                    style=row["style"],
                    lang=row["lang"],
                    methods=methods,
                )

        c.rows(out / FILES[0], run())
        sec = machine.now() - before
        entries = len(raw.NameToInfo)
    if stats["arms"] != 11880 or stats["calls"] != 4752:
        raise ValueError("Incomplete responses")
    return dict(hardware=meta, entries=entries, tally=dict(stats), elapsed_s=sec)


def main(external, controls):
    clock = admission("returns", 20)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if OUT.exists():
        raise FileExistsError(OUT)
    frozen = c.pins(BIND)
    other = receive("controls", controls)
    if other["fit"] != external:
        raise ValueError("Complete the matched fits before inference")
    fitted = receive("fit", external)
    sensor = receive("detector", fitted["detector"])
    if fitted["source"] != sensor["source"]:
        raise ValueError("Source mismatch")
    with TemporaryDirectory(dir=CACHE) as tmp:
        out = Path(tmp) / "predictions"
        out.mkdir()
        data = produce(fitted, sensor, fitted["source"], out)
        files = {k: c.sha(out / k) for k in FILES}
        c.verify(frozen)
        out.rename(OUT)
    publish(
        "returns",
        dict(
            fit=external,
            controls=controls,
            detector=fitted["detector"],
            source=fitted["source"],
            files=files,
            **data,
        ),
        clock,
        *BIND,
        E / "controls.json",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
