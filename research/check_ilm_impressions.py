"""Recompute identity separation, support and visual views before the first optimizer update."""

from hashlib import sha256
import sys
from time import perf_counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import freetype as ft

from radial.stream_folio import Glyph
from radial.ilm.impressions import mask
from research import prepare_ilm_impressions as p
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write


def positions(ids, template):
    return sorted(ids, key=lambda c: sha256((template + "/" + str(c)).encode("ascii")).hexdigest())


def black(image):
    piece = Glyph.from_image(ImageOps.invert(image).convert("RGBA"))
    return mask(piece)


def layers(name, items, challenge=False):
    face = p.Face(name)
    rendered = {}
    for i, c in enumerate(items):
        if c not in face.characters:
            continue
        if challenge or i % 97 == 0:
            # Use code points through FreeType, separately from the fontTools lookup.
            glyph = face.font.get_char_index(c)
            assert glyph == face.characters[c] and glyph != 0
            face.font.load_char(chr(c), ft.FT_LOAD_NO_BITMAP | ft.FT_LOAD_NO_HINTING)
            face.font.glyph.render(ft.FT_RENDER_MODE_NORMAL)
            data = face.font.glyph.bitmap
            if not data.rows or not data.width:
                continue
            assert data.pitch == data.width
            pixels = np.asarray(data.buffer, np.uint8).reshape(data.rows, data.width)
            yy, xx = np.nonzero(pixels)
            if len(yy) == 0:
                continue
            mark = Image.fromarray(pixels[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1])
            if max(mark.size) > 64:
                mark.thumbnail((64, 64), Image.Resampling.LANCZOS)
            raw = Image.new("L", (64, 64))
            raw.paste(mark, ((64 - mark.width) // 2, (64 - mark.height) // 2))
            b = black(raw)
        else:
            b = face.view(c)
        if b is not None:
            rendered[c] = b
    return rendered


def audit(pin):
    tick = perf_counter()
    root = cpu()
    if p.VERIFY.exists() or not __debug__ or sha(p.PREP) != pin:
        raise ValueError("Confirm preparation before checking")
    r = read(p.PREP)
    assert r["source"] == p.binding()
    assert {x.name: sha(x) for x in p.BANK.iterdir()} == r["files"]
    reference = layers("reference", range(0x4E00, 0xA000), True)
    inverse = {}
    for c, b in reference.items():
        inverse.setdefault(b, c)
    ids = positions(inverse.values(), "ilm-mark-1")
    assert len(ids) == r["census"]["kept"]
    pages = read(p.BANK / "keys.json")
    fit = read(p.BANK / "train_order.json")
    answers = read(p.BANK / "addresses.json")
    used = set()
    for split, part in (("transfer", ids[:4096]), ("calibration", ids[4096:6144])):
        assert pages[split] == positions(part, "unknown-bank")
        pixels = [reference[i] for i in pages[split]]
        assert b"".join(pixels) == (p.BANK / (split + ".u8")).read_bytes()
        used.update(pixels)
    for name in ("long", "kai", "jason"):
        names = pages["calibration" if name == "long" else "transfer"]
        queries = layers(name, names, True)
        used.update(queries.values())
        distinct = {}
        for i, x in queries.items():
            distinct.setdefault(x, []).append(i)
        eligible = [row[0] for x, row in distinct.items() if len(row) == 1 and x not in inverse]
        labels = positions(eligible, "impression-" + name)
        assert [names[x] for x in answers[name]] == labels
        assert b"".join(queries[c] for c in labels) == (p.BANK / (name + ".u8")).read_bytes()
        assert len(labels) == r["panels"][name]["kept"]
        print(name, len(labels), flush=True)

    assert fit == [i for i in ids[6144:] if reference[i] not in used]
    assert len(set(fit) & set(ids[:6144])) == 0
    array, sizes = p.fit_images(pin)
    sequence = [[reference[c]] for c in fit]
    claimed = {reference[c] for c in fit}
    for style in p.TRAIN[1:]:
        obs = layers(style, fit)
        possible = {}
        for c, v in obs.items():
            if v not in claimed and v not in used:
                possible[v] = c if v not in possible else None
        for k, c in enumerate(fit):
            image = obs.get(c)
            if possible.get(image) == c:
                sequence[k].append(image)
                claimed.add(image)
    for i, row in enumerate(sequence):
        assert len(row) == sizes[i] and b"".join(row) == array[i, : len(row)].tobytes()
    assert len(claimed) == int(sizes.sum()) == r["training"]["images"] and used.isdisjoint(claimed)
    cost = receipt(root, tick)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        p.VERIFY,
        dict(
            preparation=pin,
            source=sha(Path(__file__)),
            canonical=len(ids),
            training=len(fit),
            unique=len(claimed),
            unseen=len(used),
            training_overlap=0,
            calibration=len(answers["long"]),
            transfer={k: len(answers[k]) for k in p.TEST},
            cost=cost,
        ),
    )
    print(sha(p.VERIFY), cost)


if __name__ == "__main__":
    audit(sys.argv[1])
