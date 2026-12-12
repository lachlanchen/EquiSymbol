"""Compare a second, canvas-based renderer with the exact pixel index."""

from collections import defaultdict, Counter
from hashlib import sha256
import sys
import time

from PIL import Image, ImageDraw
from fontTools.ttLib import TTFont

from radial.stream_folio import Glyph
from radial.stream_outlines import Impressions, open_font, PREFIX
from radial.stream_raster import Tiles
from research.stream_outline_index import resources, costs, PLAN, REPORT, MANIFEST, INDEX
from research.stream_legend import sha, write, read


def other(face, c):
    tile = Image.new("L", (384, 224))
    ImageDraw.Draw(tile).text((40, 75), c, font=face, fill=255)
    rect = tile.getbbox()
    if rect is None:
        return None
    assert all(0 < x < limit for x, limit in zip(rect, tile.size * 2))
    mark = tile.crop(rect)
    mark.thumbnail((60, 60), Image.Resampling.LANCZOS)
    out = Image.new("L", (64, 64), 255)
    out.paste(Image.eval(mark, lambda x: 255 - x), ((64 - mark.width) // 2, (64 - mark.height) // 2))
    return out.convert("RGBA").tobytes()


def audit(pin):
    import unicodedata

    start = time.perf_counter()
    cg = resources()
    h = read(MANIFEST)
    if (
        h["plan"] != PLAN
        or sha(REPORT / "plan.md") != PLAN
        or sha(MANIFEST) != pin
        or h["builder"] != sha("research/stream_outline_index.py")
        or sha(INDEX) != h["digest"]
    ):
        raise ValueError("wrong source")
    api = Impressions.load(MANIFEST, pin)
    startup = time.perf_counter() - start
    assigned = set()
    index = defaultdict(list)
    positions = {}
    checks = Counter()
    group = Counter()
    examples = {}
    wrong = 0
    palette = Tiles.load()
    for source in h["faces"]:
        f = PREFIX / source["path"]
        n = source["face"]
        face = open_font(f, n)
        with TTFont(f, fontNumber=n, lazy=True) as src:
            chars = src.getBestCmap()
        missing = other(face, "\U0010ffff")
        for u, name in sorted(chars.items()):
            c = chr(u)
            if c in assigned or name == ".notdef" or unicodedata.category(c)[0] not in "LNSP":
                continue
            pixels = other(face, c)
            if pixels is None or pixels == missing:
                continue
            assigned.add(c)
            cell = api.isolated(c)
            if cell is None:
                raise RuntimeError(f"missing {u}")
            checks["reference_draws"] += 1
            if cell.rgba != pixels:
                wrong += 1
                if wrong < 4:
                    print("mismatch", hex(u), face.getname(), flush=True)
            # Full digest only accelerates enumeration. Compare actual bytes for every repeat.
            key = sha256(pixels).digest()
            if key in index:
                assert api.isolated(index[key][0]).rgba == pixels
            index[key].append(c)
            positions[u] = (key, source["path"])
        if source["assigned"] > 1000:
            print(source["name"], len(assigned), wrong, flush=True)
    assert wrong == 0 and sorted(map(ord, assigned)) == list(map(int, api.codepoints))
    hashes = sha256()
    for u, (key, path) in sorted(positions.items()):
        c = chr(u)
        cell = api.isolated(c)
        choices = tuple(sorted(index[key]))
        assert api.matches(cell.anonymous()) == choices
        assert c in choices
        # Every spelling suffers a one-byte change in an otherwise white border.
        assert not api.matches(Glyph(64, 64, b"\xfe" + cell.rgba[1:]))
        hashes.update(key + u.to_bytes(4, "little"))
        tag = "already_drawn" if c in palette.table else "previous_escape"
        which = "ambiguous" if len(choices) > 1 else "unique"
        checks[tag + "_" + which] += 1
        group[path.split("/")[-1], which] += 1
        if c in "AΑА龍水口一𒀭𓁹𒀀𡚾𬝐𣺂𠂉𠀀𐤀𐎠":
            examples[c] = dict(choices=choices, digest=cell.digest, source=path, old=tag)
    proof = dict(
        manifest=pin,
        script=sha(__file__),
        readback=hashes.hexdigest(),
        checks=checks,
        cells=len(positions),
        images=len(index),
        unique=sum(len(x) == 1 for x in index.values()),
        histogram=Counter(map(len, index.values())),
        missing_palette=len(set(palette.table) - assigned),
        one_byte_refusals=len(positions),
        examples=examples,
        groups={
            p: dict(unique=group[p, "unique"], ambiguous=group[p, "ambiguous"])
            for p in sorted({p for p, _ in group})
        },
        overhead=MANIFEST.stat().st_size + INDEX.stat().st_size,
        external_font_bytes=h["external_bytes"],
        load_seconds=startup,
        cost=costs(cg, start),
    )
    file = REPORT / "pixels.json"
    if file.exists():
        raise FileExistsError(file)
    write(file, proof)
    print("verified", sha(file), checks, proof["histogram"], proof["cost"])


if __name__ == "__main__":
    audit(sys.argv[1])
