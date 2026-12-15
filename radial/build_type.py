"""Package the local typeface demonstration. No PDF, book entry or dictionary label is required."""

from __future__ import annotations

from hashlib import sha256
import base64
import string
import json
import re

from .build_pocket import HOME, ROOT, replace1, vocabulary
from .stream_folio import Folio
from .ilm.calibrated import BRIDGE, ROOT as PACKAGE
from .ilm.language import Input
from research.fit_ilm_palette import EXTRA, render
from research.ilm_book_inputs import newtype

SCRIPTS = ("core", "frame", "camera", "glyphs", "address", "palette", "type_api", "type_ui")
SITE = ROOT / "docs" / "type.html"
RECORD = ROOT / "evidence" / "stream-v1" / "ilm" / "book" / "address" / "style" / "set" / "portable"
PIN = "059dee30bfe5df4aed0c431e1ebf49f3a0c4b519ad8becb1cd1d8d2066744d56"


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return base64.b64encode(data).decode("ascii")


def pack():
    text = string.ascii_lowercase
    source = Input("trained")
    faces = {"native": source.stream(text).visual, "serif": Folio(tuple(newtype(c) for c in text))}
    for name, (path, size) in EXTRA.items():
        faces[name] = Folio(tuple(render(ch, path, size) for ch in text))
    gallery = {k: v.framed(13) for k, v in faces.items()}
    for name, v in gallery.items():
        assert Folio.read(v) == faces[name]
    bridge = (PACKAGE / "bridge" / "latin.eqp").read_bytes()
    tests = (RECORD / "letters.json").read_bytes()
    if digest(bridge) != BRIDGE or digest(tests) != PIN:
        raise ValueError("Use the deployed map and sensor replay")
    for key, d in json.loads(tests)["runtime"].items():
        if digest((HOME / key).read_bytes()) != d:
            raise ValueError("Changed assignment or visual measurement")
    codec = vocabulary()
    assets = dict(
        palette=encode(bridge),
        tokens=encode(codec),
        faces={k: encode(v) for k, v in gallery.items()},
        meta=dict(bridge=BRIDGE, proof=PIN, prints={k: digest(v) for k, v in gallery.items()}),
    )
    body = (HOME / "type.html").read_text()
    js = "\n".join((HOME / (p + ".js")).read_text() for p in SCRIPTS)
    if re.search("</script", js, re.I):
        raise ValueError("unexpected HTML")
    for key, v in (
        ("STYLE", (HOME / "type.css").read_text()),
        ("ASSETS", json.dumps(assets, separators=(",", ":"))),
        ("PROGRAM", js),
    ):
        body = replace1(body, "<!--" + key + "-->", v)
    return body.encode("utf8")


if __name__ == "__main__":
    data = pack()
    SITE.write_bytes(data)
    print(digest(data), len(data))
