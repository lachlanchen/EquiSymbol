"""Training-only raster legends. Runtime never needs these font files."""
from pathlib import Path
import hashlib
import json
import os
import time
import unicodedata

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from research.vision_paths import ilm_root

ROOT = Path(".local/stream-v1")
EVIDENCE = Path("evidence/stream-v1")
ASSETS = Path("models/glyph-stream")
SHELF = ilm_root()/"data/etym/private/reference_shelf"
ETYM = ilm_root()/"datasets/ilm_etym"
FONTROOT = Path("/usr/share/fonts")
BANK = ROOT/"legend"
H = 48
V = 22528
CJK = (
    ("opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("opentype/noto/NotoSerifCJK-Regular.ttc", 2),
    ("opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("opentype/noto/NotoSerifCJK-SemiBold.ttc", 3),
    ("opentype/noto/NotoSansCJK-Light.ttc", 3),
    ("truetype/arphic/ukai.ttc", 0),
    ("truetype/droid/DroidSansFallbackFull.ttf", 0),
    ("truetype/hanazono/HanaMinA.ttf", 0),
    ("truetype/arphic-bsmi00lp/bsmi00lp.ttf", 0),
    ("truetype/arphic-gkai00mp/gkai00mp.ttf", 0),
)
LATIN = tuple(("truetype/"+name+".ttf", 0) for name in (
    "liberation/LiberationSans-Regular", "liberation/LiberationSans-Bold",
    "liberation/LiberationSerif-Regular", "liberation/LiberationSerif-Bold",
    "liberation/LiberationSans-Italic", "liberation/LiberationSerif-Italic",
    "liberation/LiberationMono-Regular", "lato/Lato-Regular", "lato/Lato-Bold",
    "noto/NotoSans-Regular", "noto/NotoSerif-Regular", "noto/NotoSerif-Bold",
    "dejavu/DejaVuSans", "dejavu/DejaVuSansMono", "dejavu/DejaVuSans-Bold",
    "ubuntu/Ubuntu-R", "ubuntu/Ubuntu-L", "ubuntu/Ubuntu-B"))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for s in iter(lambda: f.read(1048576), b""):
            h.update(s)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_bytes())


def font_info(name, index):
    file = FONTROOT/name
    with TTFont(file, fontNumber=index, lazy=True) as face:
        valid = set(face.getBestCmap())
    return valid, ImageFont.truetype(str(file), 36, index=index, layout_engine=ImageFont.Layout.BASIC)


def vocabulary(valid):
    # Put common symbols together and keep the radical order of the basic Han block.
    common = "".join(chr(i) for i in range(32, 127))
    common += "。，！？、；：‘’“”（）【】《》〈〉…「」『』—·〇￥°＋＝％"
    for a, b in ((0xa1, 0x250), (0x3000, 0x3040), (0x370, 0x400),
                 (0x1e00, 0x2000), (0x2000, 0x2100), (0x2190, 0x2300)):
        for i in range(a, b):
            if i in valid and unicodedata.category(chr(i))[0] in "LPSN":
                common += chr(i)
    prefix = "".join(dict.fromkeys(c for c in common if ord(c) in valid))[:768]
    basic = "".join(chr(i) for i in range(0x4e00, 0xa000))
    extension = "".join(chr(i) for i in range(0x3400, 0x4dc0) if i in valid)
    words = (prefix+basic+extension)[:V]
    assert len(set(words)) == len(words) == V and words[0] == " " and set(words).issubset(set(map(chr, valid)))
    return words


def build():
    start = time.monotonic()
    BANK.mkdir(exist_ok=True, parents=True)
    fonts = [font_info(*key) for key in CJK+LATIN]
    valid = set.union(*(f[0] for f in fonts[:len(CJK)]))
    alphabet = vocabulary(valid)
    indices = np.zeros((len(fonts), V), np.int32)
    widths = np.zeros_like(indices)
    blank = np.zeros((H,H), np.uint8)
    n = 1
    aliases = {}
    fallback = []
    # Use an append-only record for each available tile. Fallback is by array index.
    with (BANK/"atlas.bin").open("wb") as out:
        out.write(blank)
        for j, (allowed, f) in enumerate(fonts):
            count = 0
            for i, ch in enumerate(alphabet):
                if ord(ch) not in allowed:
                    continue
                tile = Image.new("L", (H,H))
                pen = ImageDraw.Draw(tile)
                x0, y0, x1, y1 = f.getbbox(ch,anchor="ls")
                a = max(4, min(46, round(f.getlength(ch))))
                offset = min(max(-x0,0), max(a-x1, 0))
                pen.text((offset,36), ch, font=f, anchor="ls", fill=255)
                if ch != " " and tile.getbbox() is None:
                    continue
                b = tile.tobytes()
                if b not in aliases:
                    out.write(b)
                    aliases[b] = n
                    n += 1
                indices[j,i] = aliases[b]
                widths[j,i] = a
                count += 1
            print((CJK+LATIN)[j], count, flush=True)
            fallback.append(V-count)
    if not (indices[:len(CJK)]>0).any(0).all():
        raise ValueError("Unsupported symbols: "+"".join(alphabet[k] for k in np.where(~(indices>0).any(0))[0]))
    first = indices.astype(bool).argmax(0)
    widths = np.where(indices!=0, widths, widths[first, np.arange(V)])
    indices = np.where(indices!=0, indices, indices[first, np.arange(V)])
    assert np.all(widths>0) and np.all(indices>0)
    assert (BANK/"atlas.bin").stat().st_size == n*H*H
    np.save(BANK/"index.npy", np.stack([indices,widths]))
    write(BANK/"alphabet.json", dict(alphabet=alphabet, blank="independent", group=128))
    write(EVIDENCE/"legend.json", dict(codepoints=V, records=n, side=H, nominal_px=36,
        distinct_positions=int(len(set(indices[0].tolist()))), build_seconds=time.monotonic()-start,
        script=sha(Path(__file__)), fonts=[dict(file=path, face=idx, sha256=sha(FONTROOT/path),
        fallbacks=fall) for (path,idx),fall in zip(CJK+LATIN,fallback)],
        files={name:sha(BANK/name) for name in ("atlas.bin","index.npy","alphabet.json")}))


if __name__ == "__main__":
    build()
