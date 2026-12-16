"""Return a locally trained compact writer to a trusted offline browser edition.

The template is an executable document. Use one whose origin and SHA-256
you have verified. A matching digest does not assess language quality.
"""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

from radial import build_web_pen as web

from .model import Model

LIMIT = 64 << 20
LAYOUT = "7caae2a30ae8b550e8f913a633a3e84983030f3f6516d60f82d7b222e5970c28"
EYE, PEN = 908352, 4107678
SIZE = 4 * (EYE + PEN + 8192 + 403)
START, END = 4 * EYE, 4 * (EYE + PEN)
MEMBERS = ("wasm", "weights", "bank", "reverse", "atlas", "hex", "alphabet", "tokens")


def _signature(data):
    return sha256(data).hexdigest()


def _bundle(item):
    return (
        json.dumps(item, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .encode("utf8")
    )


def _span(blob, field):
    tag = b'<script type="application/json" id="pen-' + field + b'">'
    if blob.count(tag) != 1:
        raise ValueError("Missing or ambiguous model data")
    start = blob.index(tag) + len(tag)
    end = blob.index(b"</script>", start)
    section = blob[start:end]
    content = json.loads(section)
    if not isinstance(content, dict) or _bundle(content) != section:
        raise ValueError("Invalid embedded data")
    return start, end, content


def _read(template, expected):
    with Path(template).open("rb") as stream:
        blob = stream.read(LIMIT + 1)
    if len(blob) > LIMIT or _signature(blob) != expected:
        raise ValueError("The trusted template SHA-256 or size disagrees")
    i, j, card = _span(blob, b"card")
    k, later, pack = _span(blob, b"data")
    if k <= j or card.get("writer") != PEN or card.get("eye") != EYE:
        raise ValueError("A compact research edition is required")
    fields = set(("format", "bytes", "sha256", "files", "payload"))
    if (
        set(pack) != fields
        or pack["format"] != web.DIALECT
        or not isinstance(pack["bytes"], int)
        or isinstance(pack["bytes"], bool)
        or not SIZE < pack["bytes"] <= LIMIT
    ):
        raise ValueError("Unsupported model packet")
    try:
        z = zlib.decompressobj(16 + zlib.MAX_WBITS)
        plain = z.decompress(base64.b64decode(pack["payload"], validate=True), pack["bytes"] + 1)
    except (zlib.error, ValueError) as exc:
        raise ValueError("Invalid compressed model") from exc
    if (
        not z.eof
        or z.unused_data
        or z.unconsumed_tail
        or len(plain) != pack["bytes"]
        or _signature(plain) != pack["sha256"]
    ):
        raise ValueError("Damaged or overlong model packet")
    items = {}
    pos = 0
    files = pack["files"]
    if not isinstance(files, list) or len(files) != len(MEMBERS):
        raise ValueError("Wrong set of assets")
    for name, row in zip(MEMBERS, files, strict=True):
        if (
            not isinstance(row, dict)
            or set(row) != {"key", "size", "sha256"}
            or row["key"] != name
            or not isinstance(row["size"], int)
            or isinstance(row["size"], bool)
            or row["size"] <= 0
        ):
            raise ValueError("Wrong asset name, order or size")
        end = pos + row["size"]
        part = plain[pos:end]
        if end > len(plain) or _signature(part) != row["sha256"]:
            raise ValueError("Damaged asset", name)
        items[name] = part
        pos = end
    if (
        pos != len(plain)
        or len(items["weights"]) != SIZE
        or not items["wasm"].startswith(b"\0asm\1\0\0\0")
    ):
        raise ValueError("Unexpected payload layout")
    return (blob[:i], blob[j:k], blob[later:]), items


def revise(template, template_sha256, weights, writer_sha256):
    """Return (document bytes, receipt) without executing any code from the template."""
    scaffold, items = _read(template, template_sha256)
    pen = Model.load(weights, writer_sha256)
    if pen.writer.mode != "small":
        raise ValueError("Supply a compact visual writer")
    body = pen.writer.writer
    header, state = web.product(body.camera, body.model)
    if _signature(header.encode()) != LAYOUT or len(state) != SIZE:
        raise ValueError("The layout of inference weights changed")
    for name, asset in web.inventory().items():
        if items[name] != asset:
            raise ValueError("This edition uses different visual assets", name)
    original = items["weights"]
    if original[:START] != state[:START] or original[END:] != state[END:]:
        raise ValueError("Incompatible camera, rotations or grouping")
    items["weights"] = state
    pack = web.pack_blobs(items)
    card = dict(display="EquiSymbol · Local", writer=PEN, eye=EYE, sha256=writer_sha256)
    a, b, c = scaffold
    data = a + _bundle(card) + b + _bundle(pack) + c
    if len(data) > LIMIT:
        raise ValueError("Returned document too large")
    receipt = dict(
        format="local-writer/1",
        template=template_sha256,
        model=card,
        layout=LAYOUT,
        body=[_signature(x) for x in scaffold],
        html_bytes=len(data),
        html_sha256=_signature(data),
        file_bytes=Path(weights).stat().st_size,
        files=pack["files"],
        packet_sha256=pack["sha256"],
        first_byte=START,
        stop_byte=END,
        before=_signature(original[START:END]),
        after=_signature(state[START:END]),
        writer_bytes=END - START,
    )
    return data, receipt


def save(template, template_sha256, weights, writer_sha256, output):
    out = Path(output)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    data, receipt = revise(template, template_sha256, weights, writer_sha256)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        stage = Path(work) / "edition"
        stage.mkdir(mode=0o700)
        target = stage / "writer.html"
        target.write_bytes(data)
        if _signature(target.read_bytes()) != receipt["html_sha256"]:
            raise OSError("Incomplete local edition")
        (stage / "receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf8"
        )
        stage.rename(out)
    return receipt


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("template", type=Path, help="Trusted offline writer.html")
    parser.add_argument("--template-sha256", required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Compact writer.safetensors")
    parser.add_argument("--sha256", required=True, help="Digest of writer.safetensors")
    parser.add_argument("--output", type=Path, required=True, help="A new, private directory")
    a = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        record = save(a.template, a.template_sha256, a.weights, a.sha256, a.output)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(record, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
