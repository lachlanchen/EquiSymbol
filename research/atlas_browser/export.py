"""Pack the actual pointer and the relevant public artwork. Exclude questions and replies."""

from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from struct import pack
from base64 import b64encode
import argparse
import json
import zlib
import numpy as np
import torch
from radial.ilm.tokens import lexicon
from radial.stream_raster import _HEX
from equisymbol import quote_visually
from equisymbol.visual_dialogue import ink, visual_order
from research.point_and_read import study as s

c = s.c
SITE = Path("docs/eyes")
R = Path("research/atlas_browser")
NOTICES = Path("models/glyph-stream/tiles")
FIXTURE = c.HOME / "atlas-browser/fixture"


def jsonbytes(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def encode(b):
    return b64encode(b).decode("ascii")


class Blocks:
    def __init__(self):
        self.data = bytearray()

    def add(self, raw):
        if isinstance(raw, np.ndarray):
            raw = raw.tobytes()
        pad = (-len(self.data)) % 4
        self.data.extend(bytes(pad))
        span = [len(self.data), len(raw)]
        self.data.extend(raw)
        return span

    def pack(self, metadata):
        data = jsonbytes(metadata)
        data += b" " * ((-len(data)) % 4)
        return pack("<I", len(data)) + data + self.data


def compressed(package):
    return zlib.compress(package, level=6)


def printer(block, book):
    # A fixed two-script compositor, independent of any subject or wording in a trial.
    ordinary = (
        [chr(i) for i in range(32, 127)]
        + [chr(i) for i in range(0x3000, 0x3040)]
        + list("“”‘’—–…，。？！：；（）［］「」《》／～．＃·＆")
    )
    repertoire = set(book.entries) | set(ordinary)
    repertoire.update(c for c in range_characters() if c)
    glyphs = {}
    data = bytearray()
    for k in sorted(repertoire):
        try:
            g = ink.letter(k)
            tile, gap = ink.shape(g.width, g.height, g.rgba)
        except ValueError:
            continue
        if tile is None:
            continue
        glyphs[k] = [len(data), *tile.size, int(gap)]
        data.extend(tile.convert("L").tobytes())
    return dict(table=glyphs, pixels=block.add(data))


def range_characters():
    # Level one of GB2312, plus the public atlas and common traditional shapes.
    for n in range(0xB0, 0xD8):
        for low in range(0xA1, 0xFF):
            yield bytes([n, low]).decode("gb2312", "ignore")
    yield from "請問顯圖畫個漢後馬傳統畫當時樣書寫從變麼演裡學筆對與幫體們簡謝給兩種篆隸國戰圖庫轉順序標題長門個這時見過線裏將專歷樣樣點樣為畫僅尋麼難來對稱練習語錄圖畫"


def optics(block, book):
    names = quote_visually.names_for(book.entries)
    small = np.rint(
        np.stack([s.m.shape_names.thumbnail(x) for x in names.shapes])
    ).astype("u1")
    keys = s.m.shape_names.features(small)
    assert np.array_equal(keys, names.keys)
    return dict(
        names=list(names.names),
        aliases=sorted(names.aliases),
        serif=block.add(names.face.astype("u1")),
        shapes=block.add(names.shapes),
        small=block.add(small),
    )


@torch.no_grad()
def weights(net):
    """Fold the frozen affine BN and the fixed simplex matrix, keeping FP32 values."""
    b = Blocks()
    layers = []

    def layer(conv, bn, residual=False):
        w = conv.weight.double()
        scale = bn.weight.double() / (bn.running_var.double() + bn.eps).sqrt()
        shift = bn.bias.double() - bn.running_mean.double() * scale
        bias = shift.float().numpy()
        if w.ndim == 3:
            w = w.unsqueeze(2)
        w = (
            (w * scale[:, None, None, None])
            .permute(2, 3, 1, 0)
            .contiguous()
            .float()
            .numpy()
        )
        kh, kw, n, m = w.shape
        sy, sx = conv.stride if len(conv.stride) == 2 else (1, conv.stride[0])
        py, px = conv.padding if len(conv.padding) == 2 else (0, conv.padding[0])
        layers.append(
            dict(
                weight=b.add(w),
                bias=b.add(bias),
                shape=[n, m, kh, kw, sy, sx, py, px, conv.dilation[-1]],
                skip=residual,
            )
        )

    for i in range(4):
        layer(net.vision[i][0], net.vision[i][1])
    layer(net.vision[4], net.vision[5])
    for z in net.context:
        layer(z.f[0], z.f[1])
        layer(z.f[3], z.f[4], True)
    final = np.concatenate(
        [
            (
                net.code.double()
                @ torch.cat(
                    (net.project.weight[:, :, 0], net.project.bias[:, None]), 1
                ).double()
            )
            .float()
            .numpy(),
            torch.cat((net.focus.weight[:, :, 0], net.focus.bias[:, None]), 1).numpy(),
        ],
        axis=0,
    )
    assert final.shape == (10, 97)
    return b.pack(
        dict(
            layers=layers,
            head=b.add(final),
            parameters=sum(v.numel() for v in net.parameters()),
        )
    )


def book_bytes(book, keys):
    """Deduplicate identical drawings within a page using the original shipping table."""
    data = Blocks()
    pages = OrderedDict()
    rectangles = {}
    # Three caption types occur only in requests for absent forms. Give them
    # their true printed labels without inventing a single reference picture.
    from radial.stream_folio import Glyph
    from PIL import Image

    placeholder = Glyph.from_image(Image.new("RGB", (128, 128), "white"))
    for key, name in s.volume.STAGES.items():
        row = s.volume.Slot(key, name, placeholder, ())
        ap = visual_order.labels(*s.volume.Table("A", (row,)).render())[0]
        rectangles[sha256(ap.tobytes()).hexdigest()] = dict(
            tile=data.add(ap), label=name
        )
    assert sorted(rectangles) == keys
    slots = 0
    for title in book.entries:
        tab = s.prior.table(book, title)
        image, boxes = tab.render()
        caps = visual_order.labels(image, boxes)
        entries = []
        for row, cap, box in zip(tab.rows, caps, boxes, strict=True):
            assert row.ink.original().size == (128, 128)
            raw = row.ink.original().convert("L")
            assert raw.convert("RGBA").tobytes() == row.ink.rgba
            assert image.crop(box).tobytes() == raw.convert("RGB").tobytes()
            key = sha256(cap.tobytes()).hexdigest()
            if key not in rectangles:
                rectangles[key] = dict(tile=data.add(cap), label=row.label)
            assert rectangles[key]["label"] == row.label
            if len(row.addresses) == 1:
                assert key in keys
            credit = []
            for x in row.addresses:
                assert x["license"] in ("CC0", "CC0 1.0", "Public domain") and x[
                    "page"
                ].startswith("https://commons.wikimedia.org/wiki/File:")
                assert x["raster"] == sha256(raw.tobytes()).hexdigest()
                credit.append(
                    {
                        k: x[k]
                        for k in (
                            "creator",
                            "license",
                            "page",
                            "timestamp",
                            "png",
                            "stage",
                        )
                    }
                )
            slots += len(credit)
            entries.append(
                dict(
                    key=key,
                    credit=credit,
                    digest=row.ink.digest,
                    ink=data.add(raw.tobytes()),
                )
            )
        pages[title] = entries
    assert slots == 3476 and set(keys) <= rectangles.keys()
    return data.pack(dict(pages=pages, labels=rectangles, addresses=slots))


def codec():
    bank = lexicon()
    tiles = bank.alphabet.spelling.tiles.table
    letters = "".join(k for k in tiles if k is not None)
    palette = b"".join(tiles[k] for k in letters)
    return jsonbytes(
        dict(
            first=bank.start,
            side=bank.code.side,
            vocab=encode(bytes.fromhex(bank.vocab)),
            bytes=[encode(t) for t in bank.alphabet.words],
            glyphs=letters,
            paint=encode(zlib.compress(palette, 6)),
            digest=sha256(palette).hexdigest(),
            hex=[encode(g.tobytes()) for g in _HEX],
        )
    )


def base(output):
    output.mkdir(parents=True, exist_ok=True)
    book = s.atlas.Atlas()
    b = Blocks()
    captions = sorted(s.prior.alphabet().values())
    plate = b.pack(
        dict(printer=printer(b, book), alphabet=optics(b, book), captions=captions)
    )
    for name, raw in [
        ("alphabet.bin", plate),
        ("plates.bin", book_bytes(book, captions)),
        ("packet.bin", codec()),
    ]:
        path = output / name
        payload = compressed(raw)
        print(name, len(payload), len(raw), flush=True)
        path.write_bytes(payload)
    code = Path("research/visible_packets/carrier.js").read_bytes()
    (output / "carrier.mjs").write_bytes(code + b"\nexport { loadCarrier };\n")
    licenses = c.read(NOTICES / "manifest.json")["notices"]
    (output / "notices.txt").write_text(
        "\n\n".join(
            name + "\n" + c.check(NOTICES / name, h).read_text()
            for name, h in sorted(licenses.items())
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resources", action="store_true")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--fit")
    a = p.parse_args()
    torch.set_num_threads(1)
    output = FIXTURE if a.fixture else SITE
    if a.resources:
        base(output)
    if a.fixture and a.fit:
        raise ValueError("Keep fixtures private")
    if a.fixture:
        torch.manual_seed(12)
        net = s.m.Net().eval()
        output.mkdir(parents=True, exist_ok=True)
        (output / "eye.bin").write_bytes(weights(net))
    if a.fit:
        fit = s.read("fit", a.fit)
        model = s.m.Reader.load(s.M, pin=fit["package"])
        assert list(model.keys) == sorted(s.prior.alphabet().values())
        (output / "eye.bin").write_bytes(weights(model.net))
    if a.fit or a.fixture:
        files = [
            "eye.bin",
            "alphabet.bin",
            "plates.bin",
            "packet.bin",
            "notices.txt",
            "carrier.mjs",
        ]
        for f in files:
            assert (output / f).is_file()
        manifest = dict(
            format="atlas/1",
            fit=a.fit,
            atlas=s.atlas.PIN,
            hashes={f: c.sha(output / f) for f in files}
            | {"eye.wasm": c.sha(SITE / "eye.wasm")},
        )
        (output / "release.json").write_bytes(jsonbytes(manifest) + b"\n")
        print(output, c.sha(output / "release.json"))


if __name__ == "__main__":
    main()
