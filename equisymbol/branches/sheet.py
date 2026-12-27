"""A photographed test and all its glyphs share the same visual path.

There are no character codes or answer labels in a saved EQS1 sheet.
The packet contains the native EQG marks and their geometry. All payloads
are bytes. Filesystem locations do not cross the service boundary.
"""

from base64 import b64decode, b64encode
from io import BytesIO
import json
from time import perf_counter
from PIL import Image, ImageOps
from radial.ilm.tokens import Pieces
from radial.stream_folio import png
from . import forms, exchange


def pack(sheet, adapt):
    head = json.dumps(
        dict(layout=sheet.geometry, screen=adapt), sort_keys=True, separators=(",", ":")
    ).encode()
    return b"EQS1" + len(head).to_bytes(4, "big") + head + sheet.packet


def reopen(data):
    h = int.from_bytes(data[4:8], "big")
    if data[:4] != b"EQS1" or not 0 < h <= 128 << 10 or len(data) <= 8 + h:
        raise ValueError("Not a complete question sheet")
    meta = json.loads(data[8 : 8 + h])
    if not isinstance(meta.get("screen"), bool):
        raise ValueError("A viewing mode is required")
    return exchange.restore(meta["layout"], data[8 + h :]).page, meta["screen"]


def read(value):
    if isinstance(value, str) and 0 < len(value) <= 4096:
        return value
    if (
        isinstance(value, list)
        and 0 < len(value) <= 4096
        and all(isinstance(t, int) and not isinstance(t, bool) for t in value)
    ):
        return Pieces.native(value).text
    raise ValueError("Provide a visible field or a short array of token IDs")


def surface(payload):
    kind = payload["kind"]
    if kind == "sheet":
        return reopen(b64decode(payload["data"], validate=True))
    if kind == "image":
        with Image.open(BytesIO(b64decode(payload["data"], validate=True))) as picture:
            if (
                picture.width * picture.height > 8000000
                or max(picture.size) > 8192
                or getattr(picture, "n_frames", 1) != 1
            ):
                raise ValueError(
                    "A single column of at most eight million pixels is required"
                )
            page = ImageOps.exif_transpose(picture)
        method = payload.get("layout", "auto")
        if method not in ("auto", "standard", "screen"):
            raise ValueError("Unknown layout")
        adaptive = method == "screen" or (
            method == "auto"
            and not (page.width == forms.WIDTH and page.height % forms.STEP == 0)
        )
        return page, adaptive
    if kind == "fields":
        parts = payload["fields"]
        if (
            not isinstance(parts, list)
            or not 4 <= len(parts) <= 8
            or payload.get("face") not in ("square", "proportional")
        ):
            raise ValueError("Missing fields")
        return forms.print_page(
            [read(p) for p in parts], int(payload["face"] == "proportional")
        )[0], False
    raise ValueError("Missing input")


def respond(net, spec, payload):
    t = perf_counter()
    page, adapt = surface(payload)
    out, archive = exchange.view(net, page, adapt=adapt)
    answer = out.record
    if not archive:
        return dict(status=answer["stop"], ms=int((perf_counter() - t) * 1000))
    packet = pack(archive, adapt)
    if len(packet) > 15 << 20:
        raise ValueError("The packet is too large for the local desk")
    i = answer["choice"]
    files = {
        "sheet.eqs": packet,
        "answer.eqg": out.payload,
        "answer.png": out.image,
        "page.png": png(archive.page),
    }
    report = answer | dict(
        ordinal=i + 1,
        adapted=adapt,
        reader=spec,
        layout=archive.geometry,
        files={k: exchange.digest(v) for k, v in files.items()},
    )
    files["reading.json"] = json.dumps(report, indent=2, allow_nan=False).encode()
    return dict(
        status=answer["stop"],
        ordinal=i + 1,
        marks=len(archive.cells),
        boxes=answer["source_boxes"],
        tie=answer["tie"],
        options=len(answer["scores"]),
        outputs={k: b64encode(data).decode("ascii") for k, data in files.items()},
        ms=round((perf_counter() - t) * 1000, 2),
    )
