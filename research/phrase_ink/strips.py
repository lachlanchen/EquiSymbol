"""Export the original cell rows from the authored paired packets for the print edition."""

from pathlib import Path
from hashlib import sha256
import json
from radial.stream_folio import png
from equisymbol.paired_stream import PairedStrip
from PIL import Image

ROOT = Path("evidence/stream-v1/phrase-ink")
BROWSER = "5917b8408e0de6a71cbd7a69b07f07412c1b91b3fa71501d6ca8b012087134c0"


def save(file, raw):
    if not file.exists():
        file.write_bytes(raw)
    assert file.read_bytes() == raw


def main():
    b = (ROOT / "browser.json").read_bytes()
    assert sha256(b).hexdigest() == BROWSER
    q = json.loads(b)
    x = q["examples"]["desktop"]
    artifacts = {}
    files = ROOT / "examples"
    for name, hash_ in (
        ("translation", x["picture"]["sha"]),
        ("train", x["intervention"]["old"]),
        ("changed", x["intervention"]["new"]),
        ("follow1", x["follow1"]["sha"]),
        ("follow2", x["follow2"]["sha"]),
    ):
        key = f"desktop-{name}.eqr"
        packet = (files / key).read_bytes()
        assert sha256(packet).hexdigest() == hash_ == q["payload"][key]
        pair = PairedStrip.loads(packet)
        assert all(v.width == v.height == 32 for v in pair.reading.cells)
        sheet = Image.new("RGBA", (len(pair) * 32, 32))
        for i, v in enumerate(pair.reading.cells):
            sheet.paste(v.original(), (i * 32, 0))
        actual = png(sheet)
        file = (
            "desktop-reply.png" if name == "translation" else "cells-" + name + ".png"
        )
        save(files / file, actual)
        artifacts[file] = dict(
            sha=sha256(actual).hexdigest(), packet=key, source=hash_, cells=len(pair)
        )
    save(
        ROOT / "strips.json",
        (
            json.dumps(
                dict(browser=BROWSER, images=artifacts, verified=True),
                sort_keys=True,
                indent=2,
            )
            + "\n"
        ).encode(),
    )


if __name__ == "__main__":
    main()
