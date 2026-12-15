"""Bind a portable illustrated edition to its fitted visual readers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .build_pocket import replace1, vocabulary
from .build_column_filter import HOME, camera as adapter, compile_filter
from .stream_ink_sheet import _HEAD
from .form_material import b64, pack, read, sha, ROOT, DATA, BASE, PREPARED
from . import form_ink as ink

DEFAULT = ROOT / "docs/forms.html"
ADDRESS = BASE / "reader/bindings.json"
FONTS = BASE / "plates.json"
LTR = BASE / "wire/result.json"
CERT = "b28819ec304ac0a0f525584466e853e5ad0a078f03e09ad96e4018eb16169e6b"


def script():
    files = [
        "core.js",
        "frame.js",
        None,
        "glyphs.js",
        "columns.js",
        "book_sheet.js",
        "book_score.js",
        "forms_engine.js",
        "stroke_camera.js",
        "form_link.js",
        "form_export.js",
        "chronicle_reader.js",
        "relay.js",
        "relay_ui.js",
        "chronicle.js",
    ]
    parts = ['"use strict";', "const BookCarrierHead=" + json.dumps(_HEAD.decode()) + ";"]
    for f in files:
        parts.append((HOME / f).read_text() if f else adapter())
    src = "\n".join(parts)
    if re.search(r"</script", src, re.I):
        raise ValueError("Unexpected script terminator in application")
    return src


def sealed_link():
    r = json.loads(read(LTR, CERT))
    for file, stamp in r["sources"].items():
        read(ROOT / file, stamp["sha256"])
    if r["python"]["digest"] != r["browser"]["digest"] or r["python"]["checked"] != 626240:
        raise ValueError("Link check failed")


def group_index(source):
    """Same anonymous order as the photographed-mark experiment. No target bank."""
    from .form_reader import public_entries

    rows = []
    for i, page in enumerate(public_entries(source)):
        keys = []
        for name in [page["head"], *page["aliases"]]:
            try:
                g = ink.as_glyph(ink.print_cell(name))
            except ValueError:
                continue
            keys.append((g.digest, "head" if name == page["head"] else "alias"))
        for j, h in enumerate(page["addresses"]):
            if not h:
                continue
            data = read(DATA / "plates" / (h + ".png"), h)
            keys.append((ink.addressed_picture(data).digest, ink.NAMES[j]))
        keys.sort()
        group = sha("".join(h for h, _ in keys).encode())
        rows.append((group, i, [h for h, _ in keys], [v for _, v in keys]))
    return sorted(rows, key=lambda z: z[0])


def optics(pins, plate):
    from .stream_stroke_recurrence import from_bytes
    from .build_stroke_camera import export

    base = BASE / "camera"
    loc = DATA / "camera"
    scores = json.loads(read(base / "result.json", pins["camera"]))
    archive = json.loads(read(base / "freeze.json", scores["freeze"]))
    data = json.loads(read(base / "sources.json", archive["source"]))
    raw = json.loads(read(loc / "sources.json", data["bindings"]["sources.json"]))
    threshold = json.loads(read(base / "thresholds.json", scores["cutoffs"]))
    if threshold["freeze"] != scores["freeze"]:
        raise ValueError("Calibration changed")
    weights = read(DATA.parent / "recurrent/eye.bin", archive["compact"])
    small = from_bytes(weights, archive["compact"])
    board = group_index(plate)
    if [q[2] for q in board] != raw["board"]:
        raise ValueError("Optical order no longer matches the gallery")
    vectors = read(loc / "observed/compact.f32", archive["files"]["compact.f32"])
    counts = [len(t[2]) for t in board]
    if len(vectors) != sum(counts) * 512:
        raise ValueError("Incomplete index")
    return dict(
        eye=export(small.net),
        counts=counts,
        vectors=pack(vectors),
        address=[q[1] for q in board],
        kind=[q[3] for q in board],
        cutoff=threshold["methods"]["compact"]["threshold"],
        criteria=scores["decision"]["compact"],
    )


def sensor(pins):
    pre = BASE.parents[1] / "column-phase"
    fit = json.loads(read(pre / "fit.json", pins["columns"]))
    read(pre / "result.json", pins["cuts"])
    raw = read(ROOT / ".local/stream-v1/column-phase/columns.f32", fit["deploy"])
    if len(raw) != 34276 * 4:
        raise ValueError("Wrong column model")
    return dict(state=b64(raw), kernel=b64(compile_filter()))


def release(pins, *, preview=False):
    sealed_link()
    plate = json.loads(read(FONTS, pins["plates"]))
    base = json.loads(read(PREPARED, pins["material"]))
    if base["receipt"] != pins["plates"]:
        raise ValueError("Unexpected catalogue")
    base.update(token=pack(vocabulary()), preview=preview, pins=pins)
    if not preview:
        from .form_reader import Reader
        from .build_form_reader import export

        verdict = json.loads(read(BASE / "result.json", pins["result"]))
        if verdict["freeze"] != pins["emissions"]:
            raise ValueError("Reader result changed")
        freeze = json.loads(read(BASE / "freeze.json", pins["emissions"]))
        model = ROOT / "models/chronicle/joint"
        if freeze["bindings"][str(model.relative_to(ROOT) / "fit.json")] != pins["joint"]:
            raise ValueError("Unexpected reader")
        base.update(
            net=export(Reader.load(model, pins["joint"]).model),
            split=sensor(pins),
            camera=optics(pins, plate),
            criteria=verdict["decision"],
        )
    return base


def common_forms(font):
    """Portable question ink, including unattested requests.

    The catalogue and its lookup keys are fixed. This extends the type case for
    running text, independently of any request list or answer vocabulary.
    """
    import base64
    import gzip

    labels = font["chars"]
    known = set(labels)
    masks = bytearray(gzip.decompress(base64.b64decode(font["tiles"]["data"], validate=True)))
    if (
        len(masks) != len(labels) * 1024
        or len(known) != len(labels)
        or sha(masks) != font["tiles"]["sha"]
    ):
        raise ValueError("Incomplete primary print case")
    for name, digest in font["fonts"].items():
        read(ink.load_font(name)[2], digest)
    extra = []
    for a, b in ((0x3400, 0x4DC0), (0x4E00, 0xA000)):
        for c in range(a, b):
            label = chr(c)
            if label in known:
                continue
            try:
                cell = ink.print_cell(label)
            except ValueError:
                continue
            extra.append(label)
            masks.extend(cell)
    if set(extra).intersection(font["absent"]):
        raise ValueError("Printed heading set changed")
    return dict(font, chars=labels + "".join(extra), tiles=pack(bytes(masks)))


PASSAGE = "81d1d2abd60e797ae3bac1d5b00b48f153da548378b4159445dd2236737ea3cd"


def passage():
    """Reuse the verified portable f32 kernel without another copy of the token table."""
    raw = read(ROOT / "docs/reader.html", PASSAGE)
    _, marker, spec = raw.partition(b'<script type="application/json" id="pack">')
    if not marker:
        raise ValueError("Missing portable passage weights")
    model = json.loads(spec.partition(b"</script>")[0])
    if (model["parameters"], model["format"], model["weights"]) != (381666, "f32", 1562688):
        raise ValueError("Passage model changed")
    if model.pop("dictionary_sha256") != sha(vocabulary()):
        raise ValueError("Conflicting token tables")
    del model["dictionary"]
    return model


def render(data):
    data["font"] = common_forms(data["font"])
    if not data["preview"]:
        data["passage"] = passage()
        data["passage_sha256"] = PASSAGE
    src = script()
    body = (HOME / "chronicle.html").read_text()
    body = replace1(body, "<!--RELAY-->", (HOME / "relay.html").read_text())
    style = (HOME / "chronicle.css").read_text() + "\n" + (HOME / "relay.css").read_text()
    if re.search(r"</style", style, re.I):
        raise ValueError("Unexpected style terminator")
    body = replace1(body, "<!--STYLE-->", "<style>\n" + style + "</style>")
    body = replace1(body, "<!--PROGRAM-->", src)
    safe = (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace("&", r"\u0026")
    )
    return replace1(body, "<!--ASSETS-->", safe).encode("utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", nargs=2, metavar=("PLATES", "MATERIAL"))
    args = parser.parse_args()
    preview = args.preview is not None
    if preview:
        pins = dict(plates=args.preview[0], material=args.preview[1])
    else:
        pins = json.loads(ADDRESS.read_bytes())
    path = args.out.resolve()
    if preview and not path.is_relative_to((ROOT / ".local").resolve()):
        parser.error("Preview under .local only")
    if path.is_relative_to((ROOT / "docs").resolve()) and path != DEFAULT:
        parser.error("Expected the single illustrated edition")
    data = release(pins, preview=preview)
    raw = render(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    print(
        json.dumps(
            dict(
                bytes=len(raw),
                sha=sha(raw),
                preview=preview,
                print=len(data["font"]["chars"]),
                pictures=len(data["book"]["art"]),
            )
        )
    )


if __name__ == "__main__":
    main()
