"""Blind five-reader comparison on selected question projections. No answer key or library."""

from collections import Counter
from html import unescape
from pathlib import Path
import sys
from time import perf_counter

import torch

from equisymbol.lines import LineReader
from equisymbol.relations import alphabet
from equisymbol.optics import press
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from radial.stream_deictic import Pointer, LIMIT
from research.line_context import collect
from research.stream_foreign_features import resources
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import questions, photograph, panel, train
from .questions import PRIVATE, PUBLIC

ALL = ("parent", *train.ARMS)
STYLES = ("predict", "context")
ORIGINAL = "0db36c91fb08f560d925deb8a917ddbe11c01aae5d3f970b9356ae38f1e6fa0d"
FRESH = PUBLIC / "emissions.json"
LEDGER = PRIVATE / "measurements.jsonl.gz"


def files(pins):
    if not __debug__ or len(pins) != len(train.ARMS) or sha(collect.NOTE) != ORIGINAL:
        raise ValueError("All four externally identified continuations required")
    checked = {m: train.verified(m, k) for m, k in zip(train.ARMS, pins, strict=True)}
    first = checked["clean"]
    for m, r in checked.items():
        assert first["bindings"] == r["bindings"] and first["training"] == r["training"]
        for a, b in zip(first["history"], r["history"], strict=True):
            assert all(a[k] == b[k] for k in ("order", "rng", "updates"))
            for kind in ["replay", "insertions"]:
                assert a[kind]["draws"] == b[kind]["draws"] and a[kind]["rows"] == b[kind]["rows"]
    eyes = {m: read(collect.NOTE)["bindings"]["training"][m]["binary"] for m in STYLES}
    assert all(sha(collect.weights(m)) == d for m, d in eyes.items())
    return dict(
        training=train.bindings(),
        fits=list(pins),
        prior=ORIGINAL,
        pointers={"parent": panel.ORIGINAL, **{m: d["weights"] for m, d in checked.items()}},
        cameras=eyes,
        implementation={
            str(Path(k).absolute().relative_to(Path.cwd())): sha(k)
            for k in (
                __file__,
                photograph.__file__,
                questions.__file__,
                collect.__file__,
                *map(str, collect.MODULES),
            )
        },
    )


def load(bind, device="cpu"):
    return {
        m: Pointer.load(
            panel.POINTER if m == "parent" else train.files(m)[1], bind["pointers"][m], device
        )
        for m in ALL
    }


def print_titles():
    assert sha(panel.DESIGN) == train.TITLES
    s = read(panel.DESIGN)
    assert sha(questions.SOURCES) == s["wire"]
    keys = {x["rank"]: (x["question"], x["ink"]) for x in s["cases"]}
    supplied = {}
    for site, item, _, _ in panel.queries(s["wire"]):
        r = panel.h(f"boundary-v1/{site}/{item['question_id']}")
        if r in keys:
            title = unescape(item["title"])
            assert keys[r][0] == panel.h(title)
            supplied[r] = title
    assert set(supplied) == set(keys)
    for key in sorted(keys):
        s = supplied[key]
        ink = lexicon().alphabet.spelling.render(s.encode()).strip_labels()
        assert ink.fingerprint == keys[key][1] and all(g.text is None for g in ink.cells)
        yield key, ink


def record(foil, models):
    cells = [g.digest for g in foil.cells]
    if not 0 < len(cells) <= LIMIT:
        return dict(state="outside", cells=cells, replies={})
    assert all(c.text is None for c in foil.cells)
    return dict(
        state="ok",
        cells=cells,
        replies={k: reader.select(foil).receipt() for k, reader in models.items()},
    )


def views(eye, png):
    try:
        picture = eye.read(png)
    except ValueError as err:
        if str(err) not in ("No lines detected", "No glyphs detected", "Image band exceeds limit"):
            raise
        return Folio(()), dict(error=str(err))
    boxes = [list(box) for row in picture.original.doc.index for box in row["boxes"]]
    assert len(boxes) == len(picture.hits) == len(picture.working)
    return Folio(picture.working.cells).strip_labels(), dict(
        boxes=boxes, slots=[h.slot for h in picture.hits], raw=[g.digest for g in picture.original.cells]
    )


def generate(bound, device, out):
    models = load(bound, device)
    quantities = Counter()
    t = perf_counter()
    for key, ink in print_titles():
        yield dict(rank=key, face="typed", eye="typed", source=ink.fingerprint, **record(ink, models))
        quantities["typed"] += 1
    assert quantities["typed"] == 384
    reference = press()
    assert reference.fingerprint == collect.run.train.REF
    grid = alphabet(reference, device=device)
    out["ready"] = perf_counter() - t
    for style, pin in bound["cameras"].items():
        t = perf_counter()
        eye = LineReader(collect.weights(style), pin, device=device, reference=reference, index=grid)
        for meta, png in photograph.pages(train.IMAGES):
            sequence, photo = views(eye, png)
            yield dict(
                rank=meta["rank"],
                face=meta["face"],
                eye=style,
                source=meta["png"],
                observation=photo,
                **record(sequence, models),
            )
            quantities[style] += 1
            if quantities[style] % 128 == 0:
                print("completed", style, quantities[style], flush=True)
        assert quantities[style] == 768
        torch.cuda.synchronize()
        out[style] = perf_counter() - t
    out["counts"] = dict(quantities)


def closure(pin):
    if not __debug__ or sha(FRESH) != pin:
        raise ValueError("Fresh result digest required")
    info = read(FRESH)
    assert info["bindings"] == files(info["bindings"]["fits"])
    assert info["ledger"] == sha(LEDGER)
    assert info["timing"]["counts"] == dict(typed=384, predict=768, context=768)
    return info


def rows(pin):
    sealed = closure(pin)
    yield from load_rows(LEDGER, sealed["ledger"])


def main(*pins):
    start = perf_counter()
    if FRESH.exists() or LEDGER.exists():
        raise FileExistsError("Retain first inference")
    bound = files(pins)
    with job(0.70) as gpu:
        assert gpu.master and gpu.world == 1
        before = energy(gpu.gpus)
        time = {}
        digest = save_rows(LEDGER, generate(bound, gpu.device, time))
        torch.cuda.synchronize()
        after = energy(gpu.gpus)
        assert sha(LEDGER) == digest and files(pins) == bound
        cost = resources(start)
        assert not cost["swap"] and cost["allocated"] < 18 * 2**30 and cost["wall_seconds"] < 5400
        write(FRESH, dict(bindings=bound, timing=time, ledger=digest, cost=cost, board=[before, after]))
        print("terminal", sha(FRESH), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
