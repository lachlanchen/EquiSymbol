"""Build independently permuted reference and observation arrays for open visual retrieval."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

from PIL import Image, __version__ as pil_version
import freetype as ft
from fontTools.ttLib import TTFont
import numpy as np

from radial.ilm.impressions import AREA, normalize
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

PUB = Path("evidence/stream-v1/jepa/impressions")
HOME = Path(".local/stream-v1/jepa/impressions")
BANK = HOME / "bank"
PLAN = PUB / "protocol.md"
PREP = PUB / "preparation.json"
VERIFY = PUB / "source_check.json"
MATERIAL = Path(".local/stream-v1/materials")
NOTO = Path("/usr/share/fonts/opentype/noto")
FONTS = Path("/usr/share/fonts/truetype")
BRUSH = MATERIAL / "brush"
FACE = MATERIAL / "calligraphic"
BOOK = {
    "reference": (NOTO / "NotoSansCJK-Regular.ttc", 2),
    "sans-bold": (NOTO / "NotoSansCJK-Bold.ttc", 2),
    "serif": (NOTO / "NotoSerifCJK-Regular.ttc", 2),
    "serif-light": (NOTO / "NotoSerifCJK-Light.ttc", 2),
    "droid": (FONTS / "droid/DroidSansFallbackFull.ttf", 0),
    "wenkai": (FACE / "lxgw/LXGWWenKai-Regular.ttf", 0),
    "iansui": (FACE / "ButTaiwan/Iansui-Regular.ttf", 0),
    "mazheng": (BRUSH / "mashanzheng/MaShanZheng-Regular.ttf", 0),
    "zhimang": (BRUSH / "zhimangxing/ZhiMangXing-Regular.ttf", 0),
    "chen": (FACE / "Chenyu-otf/ChenYuluoyan-2.0-Thin.ttf", 0),
    "long": (BRUSH / "longcang/LongCang-Regular.ttf", 0),
    "kai": (FONTS / "arphic-gkai00mp/gkai00mp.ttf", 0),
    "jason": (FACE / "jasonhandwriting/JasonHandwriting6.ttf", 0),
}
TEST = ("kai", "jason")
PANELS = ("long", *TEST)
TRAIN = tuple(f for f in BOOK if f not in PANELS)
N = 4096
CAL = 2048
RASTER = 64
POINT = 52
FACES = tuple(BOOK)
CODE = (Path(__file__), Path("radial/ilm/impressions.py"))
BLANK = bytes(AREA)


def order(c, tag="ilm-mark-1"):
    return sha256(f"{tag}/{c}".encode("ascii")).digest()


class Face:
    def __init__(self, name):
        path, number = BOOK[name]
        with TTFont(path, fontNumber=number, lazy=True) as info:
            self.characters = {
                code: info.getGlyphID(g) for code, g in info.getBestCmap().items() if g != ".notdef"
            }
        self.font = ft.Face(str(path), index=number)
        self.font.set_pixel_sizes(0, POINT)

    def render(self, c):
        if c not in self.characters:
            return None
        self.font.load_glyph(
            self.characters[c], ft.FT_LOAD_RENDER | ft.FT_LOAD_NO_HINTING | ft.FT_LOAD_NO_BITMAP
        )
        g = self.font.glyph.bitmap
        if not min(g.width, g.rows):
            return None
        if g.pitch != g.width or g.pixel_mode != ft.FT_PIXEL_MODE_GRAY or max(g.width, g.rows) > 512:
            raise ValueError("Unexpected outline geometry")
        image = Image.frombytes("L", (g.width, g.rows), bytes(g.buffer))
        box = image.getbbox()
        if box is None:
            return None
        image = image.crop(box)
        if max(image.size) > RASTER:
            image.thumbnail((RASTER, RASTER), Image.Resampling.LANCZOS)
        raw = Image.new("L", (RASTER, RASTER))
        raw.paste(image, ((RASTER - image.width) // 2, (RASTER - image.height) // 2))
        return raw

    def view(self, c):
        raster = self.render(c)
        return None if raster is None else normalize(raster)


def binding():
    return dict(
        plan=sha(PLAN),
        code={p.name: sha(p) for p in CODE},
        pillow=pil_version,
        freetype=list(ft.version()),
        hinting=False,
        fonts={k: dict(name=f.name, face=j, sha256=sha(f)) for k, (f, j) in BOOK.items()},
    )


def alphabet():
    source = Face("reference")
    pictures = {}
    counts = Counter()
    for c in range(0x4E00, 0xA000):
        b = source.view(c)
        if b is None:
            counts["missing"] += 1
        elif b in pictures:
            counts["aliases"] += 1
        else:
            counts["kept"] += 1
            pictures[b] = c
    index = {v: k for k, v in pictures.items()}
    ids = sorted(index, key=order)
    assert len(ids) > N + CAL + 8192 and len(set(index.values())) == len(ids)
    return index, dict(transfer=ids[:N], calibration=ids[N : N + CAL], fit=ids[N + CAL :]), counts


def dump(path, contents):
    with path.open("xb") as f:
        for img in contents:
            assert len(img) == AREA
            f.write(img)


def enroll(stage, index, folds):
    lookup = {v: k for k, v in index.items()}
    blocked = set(index[c] for k in ("transfer", "calibration") for c in folds[k])
    lists = {}
    report = {}
    for key in ("calibration", "transfer"):
        ids = sorted(folds[key], key=lambda c: order(c, "unknown-bank"))
        lists[key] = ids
        dump(stage / (key + ".u8"), (index[c] for c in ids))
    mapping = {}
    for style in PANELS:
        face = Face(style)
        key = "transfer" if style in TEST else "calibration"
        slots = {c: i for i, c in enumerate(lists[key])}
        data = {c: face.view(c) for c in slots}
        multiplicity = Counter(data.values())
        counts = Counter()
        keep = []
        for c, b in data.items():
            if b is None:
                counts["missing"] += 1
            elif b in lookup:
                counts["equal" if lookup[b] == c else "other_reference"] += 1
            elif multiplicity[b] > 1:
                counts["ambiguous"] += 1
            else:
                keep.append(c)
        blocked.update(set(data.values()) - {None})
        keep.sort(key=lambda c: order(c, "impression-" + style))
        if style in TEST:
            assert len(keep) >= 1024
        if not keep:
            raise ValueError("Empty observation roster")
        mapping[style] = [slots[c] for c in keep]
        dump(stage / (style + ".u8"), (data[c] for c in keep))
        assert sum(counts.values()) + len(keep) == len(slots)
        report[style] = dict(candidates=len(slots), kept=len(keep), excluded=counts)
    write(stage / "keys.json", lists)
    write(stage / "addresses.json", mapping)
    return report, blocked


def pack(stage, index, folds, blocked):
    # An excluded query can also coincide with a reference outside its own
    # split. Discard that training row rather than duplicate its canonical key.
    fit = [c for c in folds["fit"] if index[c] not in blocked]
    metadata = {}
    by = {c: [index[c]] for c in fit}
    owner = {index[c]: c for c in fit}
    for style in TRAIN[1:]:
        face = Face(style)
        counts = Counter()
        pixels = {c: face.view(c) for c in fit}
        classes = Counter(pixels.values())
        for c, b in pixels.items():
            if b is None:
                counts["missing"] += 1
            elif b in blocked:
                counts["excluded"] += 1
            elif b in by[c]:
                counts["duplicate"] += 1
            elif classes[b] > 1 or owner.get(b, c) != c:
                counts["ambiguous"] += 1
            else:
                by[c].append(b)
                owner[b] = c
                counts["kept"] += 1
        metadata[style] = counts
        print(style, counts, flush=True)
    total = sum(map(len, by.values()))
    assert min(map(len, by.values())) >= 1 and not set(owner) & blocked
    dump(stage / "fit.u8", (b for c in fit for b in by[c] + [BLANK] * (len(TRAIN) - len(by[c]))))
    write(stage / "train_order.json", fit)
    return dict(
        positions=len(fit),
        images=total,
        conflicting_references=len(folds["fit"]) - len(fit),
        sizes=Counter(map(len, by.values())),
        faces=metadata,
    )


def access(pin, need):
    if not __debug__ or sha(PREP) != pin:
        raise ValueError("Original preparation digest required")
    s = read(PREP)
    if s["source"]["code"] != {p.name: sha(p) for p in CODE}:
        raise RuntimeError("Different preparation code")
    for filename in need:
        if sha(BANK / filename) != s["files"][filename]:
            raise RuntimeError("Changed impression bank")
    return s


def fit_images(pin):
    name = "fit.u8"
    receipt = access(pin, (name,))
    p = receipt["training"]
    a = np.fromfile(BANK / name, np.uint8).reshape((p["positions"], len(TRAIN), 32, 32))
    ok = a.max(axis=(-1, -2)) > 0
    assert ok[:, 0].all() and not ((~ok[:, :-1]) & ok[:, 1:]).any()
    assert ok.sum() == p["images"]
    return a, ok.sum(axis=1)


def main(plan):
    t = perf_counter()
    root = cpu()
    if not __debug__ or sha(PLAN) != plan or PREP.exists() or BANK.exists():
        raise ValueError("Use the registered plan and a new destination")
    source = binding()
    HOME.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=HOME) as folder:
        stage = Path(folder) / "roster"
        stage.mkdir()
        index, folds, census = alphabet()
        panels, blocked = enroll(stage, index, folds)
        training = pack(stage, index, folds, blocked)
        files = {p.name: sha(p) for p in sorted(stage.iterdir())}
        assert binding() == source
        cost = receipt(root, t)
        assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
        stage.rename(BANK)
    write(
        PREP,
        dict(source=source, training=training, census=census, panels=panels, files=files, cost=cost),
    )
    print(sha(PREP), census, panels, training["positions"], training["images"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
