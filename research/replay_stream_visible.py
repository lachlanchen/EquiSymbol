"""Check the visual and lexical carriers separately for two real alphabets."""

from __future__ import annotations
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import time
import sys

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_exchange import loads
from radial.stream_folio import Glyph, Folio
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible import Visible, PIN
from research.stream_legend import EVIDENCE, ASSETS, sha, read, write
from research.stream_outline_index import REPORT, costs, resources
from research.stream_tablets import training
from research.stream_impressions import PIN as CLAY

BINDINGS = [
    Path("radial/stream_" + k + ".py")
    for k in "visible outlines actions codec exchange folio raster tape factor_code".split()
] + [ASSETS / "bytes.json", ASSETS / "tiles" / "manifest.json", Path(__file__)]
DESK = EVIDENCE / "desk" / "model.json"
OLD = "91abe75244f636ac4a00fb33b2d82d43582efc7c8e2e7c288cec99d8adbf7ddc"
PROMPTS = (
    "𒀭 𒀀 𒆠 𒈗",
    "𓁹 𓆣 𓏏",
    "水和𡚾的写法",
    "𠀀 𬝐 𣺂 𠂉",
    "𐤀 𐤁 𐤂 𐎠",
    "A Α А ⽔ 水 龍",
    "Signs 𒀭 and 𓁹:",
    "甲骨文與漢字。",
)


def example(eye):
    name, image, info = next(iter(training("fit", CLAY)))
    x = Glyph.from_image(image.crop(info["boxes"][0]["box"]))
    j = eye.joint
    typed = eye.inspect("𒀭 and 𓁹，𡚾。").visual
    mixed = Folio((*typed.cells, x, replace(x, text="A"), *typed.cells[:2]))
    raw = eye.inspect(mixed)
    picture = raw.framed(6)
    again = eye.inspect(picture)
    wire = eye.inspect(again.archive())
    assert wire.visual.strip_labels() == mixed.strip_labels()
    assert wire.reading.project() == "𒀭 and 𓁹，𡚾。\ufffc\ufffc𒀭 "
    trace = j.read(wire.lexical)
    assert trace.objects == ((len(typed), 0), (len(typed) + 1, 0))
    assert trace.cells.cells[len(typed)].rgba == x.rgba
    for i in range(2):
        assert wire.visual.cells[len(typed) + i].rgba == x.rgba
    return dict(
        source=name,
        index=0,
        sign=x.digest,
        original=wire.visual.fingerprint,
        frame=sha256(picture).hexdigest(),
        archive=sha256(again.archive()).hexdigest(),
        lexical_addresses=trace.addresses,
        objects=trace.objects,
    )


def all_letters(eye):
    t = time.perf_counter()
    j = eye.joint
    book = sha256()
    c = Counter()
    cps = eye.eyes.codepoints
    for i in range(0, len(cps), 128):
        text = "".join(map(chr, cps[i : i + 128]))
        given = eye.inspect(text, all_letters=True)
        # No text annotations cross the framed boundary.
        framed = given.framed()
        raw = Folio.read(framed)
        assert raw.strip_labels() == given.visual.strip_labels() and all(
            g.text is None for g in raw.cells
        )
        incoming = eye.eyes.project(j, raw)
        ids = j.encode(incoming.reading)
        decoded = j.read(ids)
        assert decoded.addresses == tuple(j.alphabet.encode(text))
        assert not decoded.objects and decoded.cells.project() == text
        assert given.lexical.words == ids.words
        payload = given.archive()
        received = loads(payload, j)
        assert received.surface_hash == raw.fingerprint
        assert j.read(received).cells.strip_labels() == raw.strip_labels()
        book.update(sha256(payload).digest() + sha256(ids.words).digest())
        c.update(
            frames=1,
            scalars=len(text),
            painted=len(incoming.hits),
            addresses=len(decoded.addresses),
            lexical_bytes=len(ids.words),
            frame_bytes=len(framed),
            archive_bytes=len(payload),
        )
        if i % (128 * 128) == 0:
            print(i, round(time.perf_counter() - t, 2), flush=True)
    return dict(seconds=time.perf_counter() - t, stream=book.hexdigest(), **c)


def native(eye):
    from radial.stream_unified import Model
    import torch

    torch.set_num_threads(1)
    model, card = Model.load(DESK, with_shelf=False, expected=OLD)
    reader = Visible(model.joint, eye.eyes)
    checks = []
    try:
        for text in PROMPTS:
            src = reader.inspect(text)
            baseline = model.native(model.see(text), limit=16)
            rows = []
            for value in [text, src.framed(), src.archive()]:
                r = reader.decode(model, value, limit=16)
                ans = r.generated
                assert ans.raw.prefix == baseline.raw.prefix
                assert (
                    ans.output.actions == baseline.output.actions
                    and ans.output.stop == baseline.output.stop
                )
                assert ans.visual.fingerprint == baseline.visual.fingerprint
                assert r.answer.reading.strip_labels() == ans.visual.strip_labels()
                rows.append(sha256(r.answer.archive()).hexdigest())
            assert len(set(rows)) == 1
            checks.append(
                dict(
                    text=text,
                    letters=len(src.projection.hits),
                    archive=rows[0],
                    input=src.visual.fingerprint,
                    answer=baseline.visual.fingerprint,
                    actions=list(baseline.output.actions),
                    stop=baseline.output.stop,
                )
            )
    finally:
        model.close()
    return dict(model=OLD, records=checks)


def main(pin):
    start = time.perf_counter()
    cg = resources()
    p = REPORT / "pixels.json"
    assert sha(p) == pin and read(p)["manifest"] == PIN and sha(DESK) == OLD
    result = REPORT / "transfer.json"
    if result.exists():
        raise FileExistsError(result)
    code = StreamCodec.load(ASSETS / "bytes.json")
    spec = Spellings(Tiles.load())
    eye = Visible.load(Joint(Alphabet.native(spec, code)))
    native_check = native(eye)
    print("verified", len(native_check["records"]), "continuations", flush=True)
    checks = {}
    for name, vis in (("native", eye), ("qwen", Visible(Joint(Alphabet.qwen(spec)), eye.eyes))):
        rep = example(vis)
        print(name, rep["original"], flush=True)
        batch = all_letters(vis)
        assert batch["painted"] == read(p)["unique"] and batch["scalars"] == read(p)["cells"]
        checks[name] = dict(vocabulary=vis.joint.vocab, example=rep, all=batch)
    assert checks["native"]["example"]["frame"] == checks["qwen"]["example"]["frame"]
    write(
        result,
        dict(
            checks=checks,
            activation=native_check,
            pixels=pin,
            inventory=PIN,
            bindings={str(p): sha(p) for p in BINDINGS},
            resources=costs(cg, start),
        ),
    )
    print("finished", sha(result))


if __name__ == "__main__":
    main(sys.argv[1])
