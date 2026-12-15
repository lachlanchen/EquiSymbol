"""Export an authored mixed-form question using the signed packet, without inference."""

from __future__ import annotations
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
from radial.form_ink import as_glyph, print_cell
from radial.form_material import read, sha
from radial.stream_folio import Folio
from radial.trace_print import FOLDER, PrintReader
from research.check_print_reader import EXAMPLE, ZH

CHECK = "fb1cd208f65b939d8994999979d401949ab3adcb59ee1a9878052bb3f34616ef"
DEST = FOLDER / "example"


def image(cell):
    return Image.frombytes("RGBA", (cell.width, cell.height), cell.rgba)


def join(letters):
    pixels = b"".join(g.rgba[y * 128 : (y + 1) * 128] for y in range(32) for g in letters)
    return Image.frombytes("RGBA", (32 * len(letters), 32), pixels)


def write(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"File changed at {path}")
    else:
        with path.open("xb") as f:
            f.write(raw)


def export():
    if not __debug__:
        raise RuntimeError("Need active verification")
    log = json.loads(read(FOLDER / "portable/check.json", CHECK))["checks"]
    receiver = PrintReader.load(receive_only=True)
    assert receiver.edition.reader is None
    result = {}
    figures = {}
    output = None

    def store(name, raster):
        b = BytesIO()
        raster.save(b, format="PNG", compress_level=9)
        payload = b.getvalue()
        assert Image.open(BytesIO(payload)).tobytes() == raster.tobytes()
        figures[name] = payload

    for key, text in [("ensans", EXAMPLE), ("zhsans", ZH)]:
        old = log[key]
        request = Folio(tuple(as_glyph(print_cell(c, 1)) for c in text))
        packet = bytes.fromhex(old["wire"])
        answer = receiver.deliver(request, packet=packet)
        assert request.fingerprint == old["question"]
        assert answer.reply.fingerprint == old["output"]
        assert request.cells[old["selected"]].rgba == answer.reply.cells[0].rgba
        assert answer.detail["order"] == old["order"] and answer.detail["heading"] == old["heading"]
        source = answer.original.cells
        projected = tuple(as_glyph(p) for p in receiver.faces.observe(answer.original))
        assert sum(g.rgba != v.rgba for g, v in zip(projected, source, strict=True)) == old["changes"]
        store(key + "-original", join(source))
        store(key + "-projected", join(projected))
        if output is None:
            output = answer.reply
            assert len(output.cells) == 5
            for name, g in zip(
                ("head", "first-label", "first", "second-label", "second"), output.cells, strict=True
            ):
                store("water-" + name, image(g))
            fields = answer.detail["fields"]
        else:
            assert output == answer.reply and fields == answer.detail["fields"]
        result[key] = dict(
            source=request.fingerprint,
            visible=[g.digest for g in projected],
            original=[g.digest for g in source],
            printed=text,
            wire=packet.hex(),
            selected=old["selected"],
        )
    m = dict(
        check=CHECK,
        script=sha(Path(__file__).read_bytes()),
        questions=result,
        stamps=[g.digest for g in output.cells],
        reply=output.fingerprint,
        plates=fields,
        files={name + ".png": sha(raw) for name, raw in figures.items()},
    )
    DEST.mkdir(exist_ok=True)
    for name, raw in figures.items():
        write(DEST / (name + ".png"), raw)
    encoded = (json.dumps(m, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    write(DEST / "records.json", encoded)
    print(sha(encoded), len(figures), [(p["stage"], p["source"]["file"]) for p in fields])


if __name__ == "__main__":
    export()
