"""Build one local file with one reader, one writer, and no stored replies."""

from base64 import b64encode
from html import escape
from pathlib import Path
import json

UI = Path(__file__).resolve().parent / "ui"
FILES = [UI / f for f in ("index.html", "desk.css", "desk.js", "desk-worker.js")]
CHUNK = 3 << 20


def joined(code, reader, cut):
    settings = (
        "function localReader(){return "
        + json.dumps(reader, separators=(",", ":"))
        + "}\n"
        + "function localFloor(){return "
        + json.dumps(cut, allow_nan=False)
        + "}\n"
    )
    return (
        code + b"\n" + settings.encode() + (UI / "desk-worker.js").read_bytes()
    ).decode("utf-8")


def header(blueprint, source, notice, check):
    text = (UI / "index.html").read_text()
    client = (
        "function supportAvailable(){return "
        + json.dumps(check)
        + "}\n"
        + (UI / "desk.js").read_text()
    )
    for key, data in [
        ("STYLE", (UI / "desk.css").read_text()),
        ("SCRIPT", client),
        ("WORKER", blueprint),
        ("NOTICE", escape(notice)),
        ("EXAMPLE", b64encode(source).decode()),
    ]:
        marker = "@@" + key + "@@"
        if (
            text.count(marker) != 1
            or "</script" in data.casefold()
            or "</style" in data.casefold()
        ):
            raise ValueError("Invalid embedded application")
        text = text.replace(marker, data)
    first, rest = text.split("@@PACKETS@@")
    return first.encode(), rest.encode()


def merge(fp, parts, eye, pen):
    fp.write(parts[0])
    for name, path in (("reader", eye), ("writer", pen)):
        index = 0
        size = path.stat().st_size
        with path.open("rb") as f:
            while packet := f.read(CHUNK):
                marker = f'<script type="application/octet-stream" data-part="{name}" data-size="{size}" id="{name}-{index}">'
                fp.write(marker.encode())
                fp.write(b64encode(packet))
                fp.write(b"</script>\n")
                index += 1
    fp.write(parts[1])
