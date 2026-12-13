"""Send physical fields to the released mixed-language decoder across four sources."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from dataclasses import asdict
from time import perf_counter
import sys

from PIL import Image
import numpy as np
import torch
from radial.stream_brush_carrier import Camera
from radial.stream_exchange import loads, dumps
from radial.stream_folio import Glyph, Folio
from radial.stream_unified import Model
from radial.stream_affinity import AffinityWriter
from research.check_stream_affinity_single import MIXED, ASK, MODEL, DEPLOY
from research.replay_stream_brush_carrier import (
    HOME,
    PUB,
    BASE,
    m,
    digest,
    sha,
    read,
    write,
    save_rows,
    receipt,
    cpu,
)

DESK = m.EVIDENCE / "desk" / "camera.json"
BROWSER = "f766e1b788c892971efda32c56e4919e3c8482a6b0e6296e678543dd618473b5"
KYOTO = "e5bd9f06403a1efe8e4b0e6941e1a220dd717a7826668d10c9ee319c95062af0"
SEALS = {
    192: "701f68ec8fc6bb976b195777b28f5f916009defc5049176c69c9ddf47f24967b",
    344: "9321fd16146f0cba6b8febb0e1e18f64cfbdca919bf0c23047aff5a1cb40e780",
}
JPG = Path("../ImagizedLanguageModel/references/evidence/seal_gloss_meaning_source")
RESULT = PUB / "scripts.json"
LEDGER = HOME / "scripts.jsonl.gz"
SOURCE = PUB / "result.json"


def sources(joint):
    assert sha(DESK) == BROWSER and sha(JPG / "result.json") == KYOTO
    for name in ("bone", "clay2", "print2"):
        original = m.ROOT / "studio" / ("test-" + name + ".eqg")
        receipt = read(DESK)["checks"][name]
        assert sha(original) == receipt["download"]
        page = joint.read(loads(original.read_bytes(), joint)).cells
        assert page.fingerprint == receipt["pixels"] and len(page) == receipt["cells"]
        assert all(c.text is None for c in page.cells)
        yield name, page
    glyphs = []
    for k, pin in SEALS.items():
        f = JPG / f"TE00039_{k:04d}_1.head.jpg"
        assert sha(f) == pin
        with Image.open(f) as im:
            glyphs.append(Glyph.from_image(im))
    yield "seal", Folio(tuple(glyphs))


def downstream(joint, layer, writer, wires, ask):
    # Only the inverse of the intermediate and the typed question enter this call.
    cells = Folio(tuple(layer.from_bytes(w).reading.glyph for w in wires))
    assert all(c.text is None and c.suggested is None for c in cells.cells)
    selected = writer(cells, ask, limit=48)
    raw = selected.result
    out = raw.visual
    eqg = dumps(joint.encode(out))
    reread = joint.read(loads(eqg, joint))
    assert reread.cells.fingerprint == out.fingerprint and all(not any(u) for u in reread.errors)
    return dict(
        ask=ask,
        incoming=[digest(w) for w in wires],
        source=cells.fingerprint,
        actions=[asdict(s) for s in selected.steps],
        result=out.fingerprint,
        exact=out.strip_labels() == cells.strip_labels(),
        packet=digest(eqg),
        symbols=len(out),
        stop=raw.stop,
    )


@torch.inference_mode()
def main(pin):
    start = perf_counter()
    root = cpu()
    assert __debug__ and not RESULT.exists() and not LEDGER.exists() and sha(SOURCE) == pin
    info = read(SOURCE)
    assert info["eligible"] and info["inputs"]["projection"] == sha(BASE)
    model = m.DeferredReader.load(m.MODEL, m.CARD)
    eye = Camera(model, m.CARD)
    a, pack = Model.load(DEPLOY, expected=MODEL, device="cpu", with_shelf=False)
    rows = []
    details = {}
    try:
        writer = AffinityWriter.attach(a, pack, MIXED)
        for name, origin in sources(a.joint):
            status = Counter()
            restored = []
            subset = {}
            for i, (cell, field) in enumerate(zip(origin.cells, eye.fields(origin), strict=True)):
                item = eye.layer.inspect(field)
                wire = item.to_bytes()
                back = eye.layer.from_bytes(wire)
                after = back.reading
                assert after.glyph.anonymous() == cell.anonymous()
                assert np.array_equal(back.field, field)
                assert not after.glyph.text and not after.glyph.suggested
                restored.append(after.glyph)
                status[after.decision] += 1
                if i < min(4, len(origin)):
                    subset[i] = wire
                if after.text is None and "unknown" not in subset:
                    subset["unknown"] = wire
                rows.append(
                    dict(
                        family=name,
                        i=i,
                        source=cell.digest,
                        wire=digest(wire),
                        tensor=digest(field.tobytes()),
                        detector=after.decision,
                        original=after.glyph.digest,
                        size=[cell.width, cell.height],
                        guesses=list(after.guesses),
                        number=len(wire),
                    )
                )
            cells = Folio(tuple(restored))
            assert origin.fingerprint == cells.fingerprint
            packet = dumps(a.joint.encode(cells))
            after = a.joint.read(loads(packet, a.joint)).cells
            assert after.strip_labels() == origin.strip_labels()
            recorded = read(DESK)["checks"].get(name)
            if recorded:
                assert digest(packet) == recorded["download"]
            first = [w for k, w in subset.items() if isinstance(k, int)]
            checks = [
                ("first", first[:1], ASK),
                ("in_order", first, "Copy just the pictures, in order."),
                ("permuted", first[::-1], "Copy just the pictures, in order."),
            ]
            if "unknown" in subset:
                checks.append(("unassigned", [subset["unknown"]], ASK))
            metrics = {}
            for key, inputs, prompt in checks:
                r = downstream(a.joint, eye.layer, writer, inputs, prompt)
                metrics[key] = {k: v for k, v in r.items() if k != "actions"}
                rows.append(dict(family=name, exercise=key, **r))
            details[name] = dict(
                n=len(cells),
                status=status,
                all_exact=True,
                packet=digest(packet),
                projection=cells.fingerprint,
                answers=metrics,
            )
            print(
                name,
                len(cells),
                status,
                [(x, v["exact"], v["stop"]) for x, v in metrics.items()],
                flush=True,
            )
    finally:
        a.close()
    count = sum(r["n"] for r in details.values())
    assert count == 645 and any("unassigned" in r["answers"] for r in details.values())
    programs = [
        __file__,
        "radial/stream_brush_carrier.py",
        "radial/stream_affinity.py",
        "radial/stream_mixed_writer.py",
        "radial/stream_tape.py",
        "radial/stream_exchange.py",
    ]
    write(
        RESULT,
        dict(
            projection=pin,
            photographs=KYOTO,
            browser=BROWSER,
            reader=m.CARD,
            writer=MIXED,
            assistant=MODEL,
            programs={str(Path(v).name): sha(v) for v in programs},
            pages=details,
            exact=count,
            ledger=save_rows(LEDGER, rows),
            cost=receipt(root, start),
        ),
    )
    print("sealed", sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
