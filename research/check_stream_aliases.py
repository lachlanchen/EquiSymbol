"""Exhaust the renderer and both alphabets. The visual and code paths are separate."""

from collections import Counter
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
import sys
import time

from radial.stream_actions import Alphabet, Spellings
from radial.stream_aliases import bind, export, restore, separate, HEADER, CHECK
from radial.stream_codec import StreamCodec
from radial.stream_folio import Glyph, Folio
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible import Visible, PIN
from research.stream_legend import EVIDENCE, ASSETS, read, write, sha
from research.stream_impressions import PIN as CLAY
from research.stream_outline_index import REPORT, resources, costs
from research.stream_tablets import training

DIR = REPORT / "ranks"
PLAN = "e01bca1caaedf7ac994c27dda805f6753a449fa227691fad96465f40b4de7058"
RECORD = DIR / "result.json"
TEST = "AΑА水⽔"


def refusal(lens, raw):
    try:
        restore(lens, raw)
    except ValueError:
        return True
    raise ValueError("Accepted invalid archive")


def example(lens, other, sign):
    sample = export(lens, TEST)
    d = sample.displayed
    marked = sample.archive()
    shape = d.archive()
    assert sample.bits == 7 and len(sample.rank) == 1
    assert d.reading.project() == "\ufffc" * len(TEST)
    all_codes = set()
    for labels in product(*[c for _, c in d.projection.hits]):
        text = "".join(labels)
        sender = export(lens, text)
        assert sender.displayed.archive() == shape
        rec = restore(lens, sender.archive())
        assert rec.original.project() == text
        assert sender.lexical.words == rec.lexical.words
        all_codes.add(int.from_bytes(sender.rank, "big"))
    assert all_codes == set(range(108))
    for bad in (
        bind(shape, b"\xff", False),
        bind(shape, b"\x6c", False),
        marked[:-1],
        bind(shape, b"\0" + sample.rank, False),
        marked[:10] + bytes([marked[10] ^ 1]) + marked[11:],
        marked[:-1] + bytes([marked[-1] ^ 1]),
    ):
        refusal(lens, bad)
    refusal(other, marked)
    composite = Folio((*sample.original.cells, sign, d.visual.cells[0]))
    side = export(lens, composite)
    again = restore(lens, side.archive())
    assert side.mixed and again.original.strip_labels() == composite.strip_labels()
    assert again.original.project() == TEST + "\ufffc\ufffc"
    assert lens.joint.read(again.lexical).objects == ((5, 0), (6, 1))
    # The last identical picture is an image even though its counterpart
    # at position zero has a specific scalar, and its ink is identical.
    assert again.displayed.visual.cells[-1].rgba == again.displayed.visual.cells[0].rgba
    assert again.bits == (3 * 3 * 4**4 - 1).bit_length()
    return dict(
        example=sample.stats(),
        assignments=len(all_codes),
        file=sha256(marked).hexdigest(),
        all_images=sha256(shape).hexdigest(),
        header=HEADER.size,
        checksum=CHECK,
        failures_rejected=7,
        mixed=again.stats(),
        mixed_surface=again.displayed.visual.fingerprint,
        linked=again.original.fingerprint,
    )


def audit(lens):
    t = time.perf_counter()
    counts = Counter()
    trace = sha256()
    cells = lens.eyes.codepoints
    cover = Counter()
    for i in range(0, len(cells), 128):
        text = "".join(map(chr, cells[i : i + 128]))
        item = export(lens, text)
        content = item.archive()
        unmarked, bits, mixed = separate(content)
        assert not mixed
        decoded = restore(lens, content)
        assert unmarked == decoded.displayed.archive()
        framed = decoded.displayed.framed()
        wire = Folio.read(framed)
        assert wire.strip_labels() == decoded.displayed.visual.strip_labels()
        assert item.displayed.visual.strip_labels() == wire.strip_labels()
        assert decoded.original.strip_labels() == item.original.strip_labels()
        assert decoded.original.project() == text
        check = lens.joint.read(decoded.lexical)
        assert check.addresses == tuple(lens.joint.alphabet.encode(text)) and not check.objects
        assert decoded.lexical.words == item.lexical.words
        # Independent unranking by aggregate interval subdivision in source order.
        options = [lens.eyes.matches(c) for c in wire.cells]
        count = prod(len(o) for o in options)
        assert (
            count and decoded.bits == (count - 1).bit_length() and len(bits) == (decoded.bits + 7) // 8
        )
        width = count
        a = int.from_bytes(bits, "big")
        for m, c in zip(options, text, strict=True):
            width //= len(m)
            r, a = divmod(a, width)
            assert m[r] == c
            cover[len(m)] += 1
        assert width == 1 and a == 0
        counts.update(
            letters=len(text),
            frames=1,
            frames_with_choices=int(count > 1),
            bits=decoded.bits,
            choice_bytes=len(bits),
            visual_stream_bytes=len(unmarked),
            total_bytes=len(content),
            integrity_bytes=CHECK,
            header_bytes=HEADER.size,
            png_bytes=len(framed),
            addresses=len(check.addresses),
        )
        trace.update(sha256(content).digest())
        trace.update(sha256(framed).digest())
        trace.update(sha256(item.lexical.words).digest())
        if i % 16384 == 0:
            print(i, round(time.perf_counter() - t, 2), flush=True)
    assert cover == {1: 123084, 2: 1462, 3: 204, 4: 20}
    assert counts["letters"] == 124770
    assert counts["total_bytes"] == sum(
        counts[k] for k in ("visual_stream_bytes", "header_bytes", "integrity_bytes", "choice_bytes")
    )
    return dict(
        counts=dict(counts),
        per_multiplicity=dict(cover),
        seconds=time.perf_counter() - t,
        sha=trace.hexdigest(),
    )


def main(pin):
    t = time.perf_counter()
    cpu = resources()
    if RECORD.exists() or sha(DIR / "plan.md") != PLAN or sha(__file__) != pin:
        raise ValueError("Invalid invocation or completed study")
    theory = EVIDENCE / "theory/homographs.json"
    proof = Path("research/formal/StreamHomographs.lean")
    assert read(theory)["modules"][str(proof)]["source"] == sha(proof)
    sources = [
        *map(
            lambda x: Path("radial/stream_" + x + ".py"),
            "aliases actions exchange outlines visible folio tape codec raster factor_code".split(),
        ),
        proof,
        theory,
        DIR / "plan.md",
        REPORT / "pixels.json",
        ASSETS / "bytes.json",
        ASSETS / "tiles/manifest.json",
    ]
    bindings = {str(s): sha(s) for s in sources}
    assert read(REPORT / "pixels.json")["manifest"] == PIN
    name, image, info = next(iter(training("fit", CLAY)))
    sign = Glyph.from_image(image.crop(info["boxes"][0]["box"]))
    spec = Spellings(Tiles.load())
    native = Visible.load(Joint(Alphabet.native(spec, StreamCodec.load(ASSETS / "bytes.json"))))
    partner = Visible(Joint(Alphabet.qwen(spec)), native.eyes)
    report = {}
    for key, lens, other in (("native", native, partner), ("qwen", partner, native)):
        example_stats = example(lens, other, sign)
        print(key, "checked", example_stats["assignments"], flush=True)
        report[key] = dict(**audit(lens), example=example_stats, vocabulary=lens.joint.vocab)
    if not all(sha(k) == v for k, v in bindings.items()) or sha(__file__) != pin:
        raise ValueError("Changed inputs")
    write(
        RECORD,
        dict(
            plan=PLAN,
            proof=sha(theory),
            script=pin,
            bindings=bindings,
            comparisons=report,
            fonts=PIN,
            source=name,
            source_sha=CLAY,
            first=sign.digest,
            costs=costs(cpu, t),
        ),
    )
    print(sha(RECORD), report["native"]["counts"], report["qwen"]["counts"])


if __name__ == "__main__":
    main(sys.argv[1])
