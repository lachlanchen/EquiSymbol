"""Read a pictured request and return anonymous glyphs, addresses and attributions.

Run with --text, --tokens, --utf8, a saved --sheet, --image or --glyphs.
An optional --packet replaces the two neural choices. Replaying an address
requires the same pictured request and edition. It does not run the selector.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from . import form_ink as ink
from .build_pocket import VOCAB, VOCAB_SHA
from .build_chronicle import ADDRESS, DEFAULT, HOME, adapter
from .form_archive import FILENAME, prints, lookup
from .form_material import BASE, ROOT, b64, read, sha
from .form_reader import Board, Reader, Answer
from .form_link import Link
from .stream_codec import StreamCodec
from .stream_folio import Folio, Glyph
from .stream_ink_sheet import sheet, unpack, MAX_FILE

TYPE_RECEIPT = "475a1c25a595e31008be5c4701b874265ebb0f7e56f7257caaf5e2aacfa29575"
KEY = b'<script type="application/json" id="pack">'
MODEL = ROOT / "models/chronicle/joint"


def image_stream(im, split, mode="auto"):
    """Execute the exact browser cropper on RGBA pixels. No HTML is executed."""
    path = shutil.which("node")
    if not path:
        raise RuntimeError("Photo input needs Node.js 22. Use a printed sheet or pass a glyph list.")
    script = "\n".join(
        (HOME / f).read_text() if f else adapter()
        for f in [
            "core.js",
            "frame.js",
            None,
            "forms_engine.js",
            "columns.js",
            "chronicle_reader.js",
            "photograph.cjs",
        ]
    )
    args = dict(
        width=im.width,
        height=im.height,
        mode=mode,
        source=b64(im.convert("RGBA").tobytes()),
        split=split,
    )
    with TemporaryDirectory() as tmp:
        main = Path(tmp) / "camera.cjs"
        main.write_text(script)
        run = subprocess.run(
            [path, str(main)], input=json.dumps(args).encode(), capture_output=True, timeout=60
        )
    if run.returncode:
        message = next(
            (line for line in run.stderr.decode(errors="replace").splitlines() if "Error:" in line), ""
        )
        raise ValueError("Camera failed. " + message)
    info = json.loads(run.stdout)
    records = info.pop("cells")
    info["boxes"] = [dict(line=r["line"], bounds=r["bounds"]) for r in records]
    return Folio(
        tuple(
            Glyph(r["width"], r["height"], base64.b64decode(r["rgba"], validate=True)) for r in records
        )
    ), info


def page(path):
    if path.stat().st_size > 24 * 1024 * 1024:
        raise ValueError("Maximum photo is 24 MiB")
    with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as im:
        if max(im.size) > 16384 or im.width * im.height > 5000000 or getattr(im, "is_animated", False):
            raise ValueError("Use a single frame up to five megapixels")
        return ImageOps.exif_transpose(im).convert("RGBA")


@dataclass(frozen=True)
class Delivery:
    original: Folio
    reply: Folio
    packet: bytes
    detail: dict

    def save(self, dst):
        files = {
            "ask.html": sheet(self.original),
            "glyphs.html": sheet(self.reply),
            "glyphs.png": self.reply.framed(),
            "address.bin": self.packet,
        }
        if (
            unpack(files["ask.html"]) != self.original
            or unpack(files["glyphs.html"]) != self.reply
            or Folio.read(files["glyphs.png"]) != self.reply
        ):
            raise ArithmeticError("Visible return lost pixels")
        meta = dict(self.detail, files={k: sha(v) for k, v in files.items()})
        files["selection.json"] = (
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode()
        dst = Path(dst)
        if (
            meta["edition"] == "private"
            and dst.resolve().is_relative_to(ROOT)
            and not dst.resolve().is_relative_to((ROOT / ".local").resolve())
        ):
            raise ValueError("Keep the local volume outside the public source tree")
        dst.mkdir(parents=True, exist_ok=False, mode=0o700)
        for k, v in files.items():
            with (dst / k).open("xb") as out:
                out.write(v)
        return meta


class Edition:
    def __init__(self, data, codec, reader=None):
        self.codec = codec
        self.pins = data["pins"]
        self.private = bool(data.get("archive"))
        self.prints = prints(data["font"])
        self.book = data["book"]
        self.split = data.get("split")
        self.rows = self.book["rows"]
        self.refs = self.book["refs"]
        kg = tuple(self.prints[k] for k in ink.TITLES)
        if data["labels"] != ink.TITLES:
            raise ValueError("Different headings")
        self.channel = Link(kg)
        rows = []
        self.rasters = {}
        for i, row in enumerate(self.rows):
            column = []
            for j, k in enumerate(row["fields"]):
                if k is None:
                    column.append(None)
                    continue
                ref = self.refs[k]
                u = ref["raster"]
                self.rasters[u] = None if u in self.rasters else (i, j, k)
                column.append(ref["png"])
            rows.append(tuple(column))
        self.board = Board(kg, tuple(rows), lookup(self.rows, data["font"]))
        self.reader = reader

    @classmethod
    def load(cls, private=False, device="cpu", receive_only=False):
        from .build_local_chronicle import INDEX

        doc = (FILENAME if private else DEFAULT).read_bytes()
        if doc.count(KEY) != 1:
            raise ValueError("Expected one complete illustrated edition")
        data = json.loads(doc.partition(KEY)[2].partition(b"</script>")[0])
        pins = json.loads(ADDRESS.read_bytes())
        if (
            data["preview"]
            or bool(data.get("archive")) != private
            or any(data["pins"].get(k) != v for k, v in pins.items())
        ):
            raise ValueError("Wrong edition or model")
        if private and data["pins"]["local_index"] != INDEX:
            raise ValueError("Wrong archival edition")
        integrity = json.loads(read(BASE / "reader/type_preview.json", TYPE_RECEIPT))
        surface = integrity["local" if private else "public"]
        if data["font"]["tiles"]["sha"] != surface["type_case_sha256"]:
            raise ValueError("Type case changed")
        fit = json.loads(read(BASE.parents[1] / "column-phase/fit.json", pins["columns"]))
        if sha(base64.b64decode(data["split"]["state"], validate=True)) != fit["deploy"]:
            raise ValueError("Column eye changed")
        read(VOCAB, VOCAB_SHA)
        return cls(
            data,
            StreamCodec.load(VOCAB),
            None if receive_only else Reader.load(MODEL, pins["joint"], device),
        )

    def text(self, value):
        if not 1 <= len(value) <= 320:
            raise ValueError("Expected 1–320 printable cells")
        for ch in value:
            if ch not in self.prints:
                raise ValueError(f"No shared print for {ch!r}. Supply a glyph stream.")
        return Folio(tuple(ink.as_glyph(self.prints[c]) for c in value))

    def photo(self, im, mode="auto"):
        if mode == "auto" and max(im.size) <= 128:
            g = Glyph.from_image(im)
            if self.identify(g) is not None:
                return Folio((g,)), dict(route="digital")
        return image_stream(im, self.split, mode)

    def art(self, h):
        raw = base64.b64decode(self.book["art"][h], validate=True)
        if sha(raw) != h:
            raise ValueError("Plate hash mismatch")
        return raw

    def identify(self, g):
        if g.width != g.height or g.width not in ((32, 64) if self.private else (128,)):
            return None
        addr = self.rasters.get(sha(g.original().convert("L").tobytes()))
        if addr is None:
            return None
        i, j, k = addr
        image = self.refs[k]
        if ink.addressed_picture(self.art(image["png"])) != g.anonymous():
            return None
        return dict(row=i, stage=j, ref=k, head=self.rows[i]["head"], source=image)

    def deliver(self, source, *, packet=None, typed=None, view=None):
        """The output stream is assembled only from the decoded visual message."""
        q = source.strip_labels()
        fields = ink.cells(q)
        via = packet is not None
        if packet is None:
            if self.reader is None:
                raise ValueError("This receiver requires a visual message")
            choice = self.reader.predict(self.board, q)
            if not choice.stop:
                raise ValueError("Missing stop")
            packet = self.channel.encode(choice.position, choice.addresses)
        pos, addresses, errors = self.channel.decode(packet, len(q))
        row = self.board.directory.find(fields[pos])
        a = Answer(pos, row, addresses, True, None)
        if not via and (
            (pos, row, addresses) != (choice.position, choice.row, choice.addresses) or any(errors)
        ):
            raise ArithmeticError("Visual channel mismatch")
        stream = a.return_stream(self.board, q, self.art)
        msg = []
        page = None if row is None else self.rows[row]
        if page is not None:
            for j in addresses:
                n = page["fields"][j]
                msg.append(
                    dict(
                        field=ink.TITLES[j],
                        stage=ink.NAMES[j],
                        source=None if n is None else self.refs[n],
                    )
                )
        info = dict(
            schema="equiform/native/1",
            edition="private" if self.private else "commons",
            mode="received" if via else "selected",
            pins=self.pins,
            view=view,
            question=q.fingerprint,
            input=[g.digest for g in q.cells],
            position=pos,
            zero_based=True,
            page=row,
            order=list(addresses),
            fields=msg,
            heading=page["head"] if page else None,
            authority=None if not page else dict(mandarin=page["pron"], english=page["meaning"]),
            stop=True,
            exact_plate=self.identify(stream.cells[0]) if page is None else None,
            channel=dict(hex=packet.hex(), corrected=list(errors)),
            output=[g.digest for g in stream.cells],
            reading=None,
        )
        # Projection is a final, optional view. It can never change either choice.
        if typed is not None and self.text(typed) == q:
            c = typed[pos]
            info["reading"] = dict(text=c, ids=self.codec.encode(c), utf8=list(c.encode()))
        return Delivery(q, stream, packet, info)


def query(vol, a):
    if a.sheet:
        if a.sheet.stat().st_size > MAX_FILE:
            raise ValueError("Oversized carrier")
        return unpack(a.sheet.read_bytes()), None, dict(route="sheet")
    if a.glyphs:
        if len(a.glyphs) > 320:
            raise ValueError("Too many glyph cells")
        return Folio(tuple(Glyph.from_image(page(f)) for f in a.glyphs)), None, dict(route="glyphs")
    if a.image:
        q, view = vol.photo(page(a.image), a.layout)
        return q, None, view
    if a.tokens is not None:
        codes = json.loads(a.tokens)
        if not isinstance(codes, list) or len(codes) > 1280:
            raise ValueError("Expected a list of token numbers")
        value = vol.codec.decode(codes)
    elif a.utf8 is not None:
        value = bytes.fromhex(a.utf8).decode()
    else:
        value = a.text
    return vol.text(value), value, dict(route="type")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--utf8", help="Hexadecimal bytes")
    g.add_argument("--tokens", help="JSON array of native token IDs")
    g.add_argument("--sheet", type=Path, help="Anonymous glyphs.html or ask.html")
    g.add_argument("--image", type=Path, help="Printed page, mark or framed glyphs.png")
    g.add_argument(
        "--glyphs", type=Path, nargs="+", help="One image per mark, at most 128 by 128 pixels each"
    )
    p.add_argument(
        "--layout", choices=["auto", "single", "vertical", "horizontal", "plain"], default="auto"
    )
    p.add_argument("--packet", type=Path, help="Decode a 46 byte address with this question")
    p.add_argument("--private", action="store_true", help="Use the separate local catalogue")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.layout != "auto" and not a.image:
        p.error("Layout applies only to --image")
    if a.packet:
        if a.packet.stat().st_size != 46:
            p.error("Expected a 46 byte message")
        packet = a.packet.read_bytes()
    else:
        import torch

        torch.set_num_threads(1)
        packet = None
    try:
        vol = Edition.load(private=a.private, receive_only=packet is not None)
        q, typed, view = query(vol, a)
        item = vol.deliver(q, packet=packet, typed=typed, view=view)
        meta = item.save(a.out)
    except (ValueError, OSError) as ex:
        p.error(str(ex))
    display = {
        k: meta[k]
        for k in ("position", "heading", "authority", "reading", "mode", "stop", "exact_plate")
    }
    display["fields"] = [dict(stage=f["stage"], present=bool(f["source"])) for f in meta["fields"]]
    display["ink"] = str(a.out / "glyphs.png")
    print(json.dumps(display, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
