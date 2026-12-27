"""Bind column identities to pairs of actual pictures. The serving model needs no vocabulary."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import unicodedata
from PIL import ImageFont, ImageDraw, Image
import numpy as np
from fontTools.ttLib import TTFont
from research.twin_print import draw
from . import study as s
from .study import c


def vocab():
    words = c.check(s.CARD / "vocab.txt", s.CKIP["vocab.txt"]).read_text().split("\n")
    assert words[-1] == "" and len(words) == 21129 and len(set(words)) == len(words)
    assert words[100:104] == ["[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    return words[:-1]


def identity(image):
    return bytes([image.width]) + image.tobytes()


def other(path, idx):
    with TTFont(path, fontNumber=idx) as face:
        good = set(face.getBestCmap())
    font = ImageFont.truetype(str(path), 26, index=idx)

    def paint(ch, fallback):
        if ord(ch) not in good:
            return fallback
        y = Image.new("L", (32, 32), 255)
        draw = ImageDraw.Draw(y)
        w = font.getlength(ch)
        draw.text(((32 - w) / 2, 26), ch, font=font, fill=0, anchor="ls")
        if y.getextrema()[0] > 128:
            return fallback
        return y

    return paint


def main():
    t, b = s.begin("alphabet", s.R / "alphabet.py", Path("research/twin_print/draw.py"))
    b.update(s.fonts())
    s.assets()
    words = vocab()
    items = [(i, v) for i, v in enumerate(words) if len(v) == 1]
    assert len(items) == 8000
    skipped = Counter()
    classes = {}
    for i, ch in items:
        if ch.isspace() or unicodedata.category(ch).startswith("C"):
            skipped["blank_or_control"] += 1
            continue
        try:
            images = tuple(draw.tile(ch, f) for f in s.STYLES)
        except ValueError as ex:
            skipped[str(ex)] += 1
            continue
        if max(x.width for x in images) > 32:
            skipped["wide"] += 1
            continue
        key = sha256(b"".join(map(identity, images))).hexdigest()
        row = classes.setdefault(key, dict(key=key, images=images, labels=[]))
        assert all(
            identity(a) == identity(b1)
            for a, b1 in zip(images, row["images"], strict=True)
        )
        row["labels"].append(i)
    n = len(classes)
    assert 7000 <= n <= 8544
    keys = sorted(classes)
    tiles = np.zeros((4, n, 32, 32), dtype=np.uint8)
    widths = np.zeros((4, n), dtype=np.int64)
    extra = [other(s.FONT_ROOT / f, 2 if "noto" in f else 0) for f in list(s.FONTS)[1:]]
    larger = []
    labels = []
    visible = {}
    technical = set(s.SECTIONS)
    for j, k in enumerate(keys):
        row = classes[k]
        chars = [words[code] for code in row["labels"]]
        labels.append(row["labels"])
        for ch in chars:
            visible[ch] = j
            if ch.isascii() or unicodedata.category(ch)[0] in "PSN" or ch in technical:
                larger.append(j)
        X = row["images"]
        for r, img in enumerate([*X, *(paint(chars[0], X[0]) for paint in extra)]):
            assert img.height == 32 and 1 <= img.width <= 32
            widths[r, j] = img.width
            tiles[r, j, :, : img.width] = 255 - np.asarray(img)
    assert all(ch in visible for ch in technical)
    tags = np.asarray([visible[ch] for ch in s.SECTIONS], np.int64)
    assert np.all(tiles.max((2, 3)) > 0) and np.all(widths > 0)
    # The two public faces must agree with the columns that were sorted.
    for j, key in enumerate(keys):
        sequence = b"".join(
            bytes([w]) + bytes(255 - tiles[r, j, :, :w])
            for r, w in enumerate(widths[:2, j])
        )
        assert sha256(sequence).hexdigest() == key
    col = c.save(s.W / "columns.json", dict(labels=labels, keys=keys))
    arrays = dict(
        tiles=tiles,
        widths=widths,
        tags=tags,
        extras=np.array(sorted(set(larger)), np.int64),
    )
    store = c.install(s.ALPHABET, lambda out: np.savez(out, **arrays))
    with np.load(s.ALPHABET, allow_pickle=False) as z:
        for k, v in arrays.items():
            assert np.array_equal(z[k], v)
    print(
        "admitted",
        n,
        len(visible),
        "extra",
        len(arrays["extras"]),
        "min widths",
        widths.min(1),
        "skipped",
        skipped,
        flush=True,
    )
    s.publish(
        "alphabet",
        t,
        b,
        card=s.CKIP,
        version=s.VERSION,
        n=n,
        aliases=sum(len(v) > 1 for v in labels),
        accepted=len(visible),
        original=len(items),
        skipped=skipped,
        histogram=[dict(sorted(Counter(map(int, a)).items())) for a in widths],
        columns=col,
        shapes=store,
        minimum=int(widths.min()),
    )


def columns(meta):
    z = c.read(s.W / "columns.json", meta["columns"])
    assert len(z["keys"]) == len(z["labels"]) == meta["n"]
    assert z["keys"] == sorted(set(z["keys"]))
    return z["labels"]


def direction(meta, word_vectors):
    """Resolve printed aliases once when assembling the checkpoint."""

    labels = columns(meta)
    assert word_vectors.shape == (21128, 768)
    marker = word_vectors[100:104].clone()
    dirs = word_vectors[[x[0] for x in labels]].clone()
    for j, codes in enumerate(labels):
        if len(codes) > 1:
            dirs[j] = word_vectors[codes].float().mean(0)
    return dirs, marker


if __name__ == "__main__":
    assert len(sys.argv) == 1
    main()
