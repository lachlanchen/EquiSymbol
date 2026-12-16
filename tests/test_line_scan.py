"""Exhaustive code check and a numerical and pixel replay on bounded print."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageFont, ImageDraw, ImageOps
import torch

from equisymbol.code import encode
from equisymbol.layout import LineInput, paragraph
from equisymbol.lines import measure
from equisymbol.vision import PREDICT
from radial import build_line_pen as lib
from radial.ilm import line_net


def print_cases():
    path = "/usr/share/fonts/opentype/noto/Noto{}CJK-Regular.ttc"
    for j, (face, text, size) in enumerate(
        [
            ("Sans", "Rain and light\n山水田园", 32),
            ("Serif", "Small signs, large distances.\nNew forms and older forms.", 30),
            (
                "Sans",
                "Read the question first, then look for the two named things.\n请问门外有几个人？",
                35,
            ),
            ("Serif", "Over the hills\n辞海与千字文", 22),
        ]
    ):
        font = ImageFont.truetype(path.format(face), size, index=2)
        image = Image.new("RGBA", (1380, 156), "white")
        draw = ImageDraw.Draw(image)
        draw.multiline_text((19, 14), text, spacing=14, font=font, fill="black")
        if j == 0:
            image = ImageOps.invert(image.convert("RGB")).convert("RGBA")
        if j == 2:
            image = image.resize((1760, 204), Image.Resampling.LANCZOS)
        if j == 3:
            a = np.array(image)
            a[:, :, 3] = 255 - a[:, :, 0]
            a[:, :, :3] = [34, 51, 80]
            image = Image.fromarray(a)
        yield image
    yield Image.new("RGBA", (59, 34), "white")


def digest(g):
    return sha256(g.rgba).hexdigest()


@torch.no_grad()
def test_detector(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path
    net = line_net.load(*PREDICT)
    files = lib.line_files(net)
    assert len(files["weights"]) == 4 * line_net.encoder_parameters(net)["total"] == 988880
    for name, raw in files.items():
        (path / name).write_bytes(raw)
    (path / "atlas").write_bytes(lib.web.inventory()["atlas"])
    (path / "codes").write_bytes(encode(np.arange(line_net.ALPHABET)).astype("u1").tobytes())
    scans = list(print_cases())
    specs = []
    for i, im in enumerate(scans):
        specs.append(dict(id=i, width=im.width, height=im.height, blank=i == 4))
        (path / f"{i}.rgba").write_bytes(im.tobytes())
    (path / "inventory.json").write_text(json.dumps(specs))
    subprocess.run(
        ["node", str(Path(__file__).with_name("line_scan_check.cjs")), str(path)],
        timeout=120,
        check=True,
    )
    diffs = []
    for w in [2, 16, 128, 508, 512, 514, 672, 988, 1024, 1026, 2000, 2002, 2004, 2048, 2980, 2982]:
        i = np.arange(32 * w)
        band = ((i * 407 + 5641 + (i >> 3) * 23) % 256).reshape(1, 32, w)
        coords, h = net(torch.tensor(band, dtype=torch.float32) / 255)
        pairs = [("coords", coords[0]), ("codes", net.classify(h[0]))]
        for name, expected in pairs:
            got = np.fromfile(path / f"{w}-{name}", dtype="<f4").reshape(expected.shape)
            error = float(abs(expected.numpy() - got).max())
            diffs.append(error)
            assert error < 0.0005, (name, w, error)
    layer = LineInput(match=False)
    records = json.loads((path / "read.json").read_bytes())
    assert len(records) == 12
    counts = []
    for i, image in enumerate(scans[:-1]):
        d, bands = measure(image)
        assert (path / f"{i}.dark").read_bytes() == d.tobytes()
        for j, b in enumerate(bands):
            got = (path / f"{i}-{j}.band").read_bytes()
            assert got == b.picture.tobytes(), (i, j, len(got), b.picture.size)
        original = layer.observe(image)
        counts.append(len(original.hits))
        for item in records[3 * i : 3 * i + 3]:
            assert item["id"] == i
            view = paragraph(original, view=item["view"])
            assert item["bands"] == [[b.box[1], b.box[3]] for b in bands]
            where = []
            actual = []
            for p in view.original.doc.index:
                if p["kind"] == "layout":
                    where.append(None)
                    continue
                for step, box in enumerate(p["boxes"], p["start"]):
                    source = len(actual)
                    h = original.hits[source]
                    actual.append(
                        [
                            p["line"],
                            h.time,
                            list(box),
                            list(h.digits),
                            h.local,
                            h.errors,
                            step,
                            digest(original.original.cells[source]),
                        ]
                    )
                    where.append(source)
            assert actual == item["rows"], (i, item["view"])
            assert where == item["positions"]
            assert item["cells"] == [[g.width, g.height, digest(g)] for g in view.working.cells]
    print(
        "coordinate and symbol maximum",
        max(diffs),
        "centers",
        counts,
        "module bytes",
        len(files["wasm"]),
    )
