"""Ship a self-contained visual stream viewer. No prompts are sent to a server."""

from __future__ import annotations

from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json
import zlib
import sys

from radial.ilm.tokens import lexicon
from radial.stream_raster import _HEX
from radial import stream_exchange

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
PAGE = ROOT / "docs/marks.html"
SAMPLES = ROOT / "evidence/stream-v1/reading-edition/samples"
BROWSER = ROOT / "evidence/stream-v1/reading-edition/browser.json"
DIGEST = "c63c5d75ada77da197e7768864c67ed1e664d8a5d20a4f0dcdad295730e7fe3f"


def pinned(path, digest):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(path)
    return payload


def enc(x):
    return b64encode(x).decode("ascii")


def content():
    result = json.loads(pinned(BROWSER, DIGEST))
    bank = lexicon()
    paint = bank.alphabet.spelling.tiles.table
    letters = "".join(k for k in paint if k is not None)
    palette = b"".join(paint[k] for k in letters)
    folder = ROOT / "models/glyph-stream/tiles"
    notes = json.loads((folder / "manifest.json").read_bytes())["notices"]
    sources = "\n\n".join(
        name + "\n" + pinned(folder / name, h).decode("utf-8")
        for name, h in sorted(notes.items())
    )
    config = dict(
        first=bank.start,
        side=bank.code.side,
        vocab=enc(bytes.fromhex(bank.vocab)),
        bytes=[enc(t) for t in bank.alphabet.words],
        glyphs=letters,
        paint=enc(zlib.compress(palette, level=6)),
        digest=sha256(palette).hexdigest(),
        hex=[enc(digit.tobytes()) for digit in _HEX],
        license=sources,
    )
    samples = {}
    for k, v in result["browser"]["cases"].items():
        eq = pinned(SAMPLES / (k + ".eqg"), v["packet_sha256"])
        sheet = bank.read(stream_exchange.loads(eq, bank))
        assert sheet.cells.fingerprint == v["hash"]
        record = dict(
            question=v["question"],
            arm=v["arm"],
            mode=v["mode"],
            data=enc(eq),
            count=len(sheet.cells),
            stop=v["stop"],
            hash=sheet.cells.fingerprint,
            source=v["source"],
            size=len(eq),
            seconds=v["seconds"],
            references=[],
        )
        trace_path = k + ".json"
        trace = json.loads(pinned(SAMPLES / trace_path, result["files"][trace_path]))[
            "trace"
        ]
        for i in v.get("aligned", []):
            g = sheet.cells.cells[i["cell"]]
            e = trace["sheet"]["entries"][i["number"] - 1]
            assert g.digest == e["digest"] == i["digest"]
            record["references"].append(
                dict(
                    ordinal=i["cell"],
                    address=i["number"],
                    shape=i["digest"],
                    field=e["label"],
                    source=e["addresses"][0].get("page")
                    if e.get("addresses")
                    else None,
                )
            )
        samples[k] = record
    assert (
        len(samples) == 19
        and samples["water"]["hash"] == samples["reentered"]["source"]
    )
    return dict(config=config, samples=samples)


def write(dst):
    data = content()
    src = (HOME / "view.html").read_text()
    params = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    for key, value in [
        ("CARRIER", (HOME / "carrier.js").read_text()),
        ("DISPLAY", (HOME / "view.js").read_text()),
        ("DATA", params),
    ]:
        code = "%%" + key + "%%"
        assert src.count(code) == 1 and "</script" not in value.lower()
        src = src.replace(code, value)
    dst.write_text(src)
    print(
        "Viewer",
        sha256(dst.read_bytes()).hexdigest(),
        len(dst.read_bytes()),
        len(data["samples"]),
    )


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else PAGE)
