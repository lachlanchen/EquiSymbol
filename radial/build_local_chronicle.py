"""Render the workstation-only secondary volume. Never copy it into docs/."""

from __future__ import annotations

import argparse
import json
import os


from . import form_archive as local
from . import form_ink as ink
from .form_material import read, sha, pack, BASE, DATA
from .build_chronicle import ADDRESS, sealed_link, render, vocabulary, DEFAULT


INDEX = "13aee889f9361b5306276b56c7afad8ffe60d3613a67a2bc7f33d00770632dc0"
CERT = local.PUBLIC / "release.json"


def enrolled(catalogue):
    """Yield groups of only the photographed queries permitted by this edition."""
    rows = catalogue["book"]["rows"]
    tiles = local.prints(catalogue["font"])
    directory = local.lookup(rows, catalogue["font"])
    for i, r in enumerate(rows):
        keys = [
            ("head" if c == r["head"] else "alias", tiles[c])
            for c in (r["head"], *r["names"])
            if c in tiles and directory.find(tiles[c]) == i
        ]
        keys.extend((ink.NAMES[j], k) for j, k in enumerate(r["fields"]) if k is not None)
        if not keys:
            raise ValueError("Empty illustrated record")
        yield keys


def quantized_camera(catalogue, photo, descriptor):
    from .stream_stroke_recurrence import from_bytes
    from .build_stroke_camera import export

    decision = json.loads(read(BASE / "camera/result.json", photo))
    archive = json.loads(read(BASE / "camera/freeze.json", decision["freeze"]))
    audit = json.loads(read(local.NOTE, descriptor))
    if audit["eye"] != archive["compact"] or audit["archive"] != INDEX or audit["comparison"] != photo:
        raise ValueError("Unknown optical weights or page images")
    model = from_bytes(read(DATA.parent / "recurrent/eye.bin", archive["compact"]), archive["compact"])
    keytypes = [[stage for stage, _ in line] for line in enrolled(catalogue)]
    n = sum(map(len, keytypes))
    values = read(local.DESCRIPTORS, audit["vectors"])
    if (
        len(values) != 128 * n
        or sha(json.dumps(keytypes, separators=(",", ":")).encode()) != audit["order"]
    ):
        raise ValueError("Expected one quantized direction per image")
    return dict(
        eye=export(model.net),
        counts=list(map(len, keytypes)),
        vectors=pack(values),
        quantized=True,
        address=list(range(len(keytypes))),
        kind=keytypes,
        cutoff=None,
        criteria=None,
    )


def render_archive(reader=None, descriptors=None):
    sealed_link()
    data = local.material(INDEX)
    data["token"] = pack(vocabulary())
    data["preview"] = reader is None
    if reader is not None:
        if not descriptors:
            raise ValueError("No camera receipt")
        public = read(DEFAULT, reader)
        boundary = b'<script type="application/json" id="pack">'
        if public.count(boundary) != 1:
            raise ValueError("Unexpected application boundary")
        published = json.loads(public.partition(boundary)[-1].partition(b"</script>")[0])
        pins = json.loads(ADDRESS.read_bytes())
        if published["pins"] != pins or published.get("archive") or published["preview"]:
            raise ValueError("Expected complete public reader")
        read(BASE / "result.json", pins["result"])
        # The *same* in-browser network, without converting or refitting its weights.
        data.update(
            net=published["net"],
            split=published["split"],
            criteria=published["criteria"],
            camera=quantized_camera(data, pins["camera"], descriptors),
            pins=dict(**pins, public=reader, local_index=INDEX, local_camera=descriptors),
        )
        target = local.FILENAME
    else:
        data["pins"] = dict(local_index=INDEX)
        target = local.LOCAL / "layout.html"
    raw = render(data)
    if (
        target.resolve().parent != local.LOCAL.resolve()
        or local.LOCAL.resolve().is_relative_to(DEFAULT.parent.resolve())
        or not target.resolve().is_relative_to(DATA.resolve())
    ):
        raise ValueError("Unexpected private output location")
    if target.is_symlink():
        raise ValueError("Refusing a redirected file")
    scratch = local.LOCAL / "assembly.tmp"
    with scratch.open("xb") as f:
        f.write(raw)
    scratch.replace(target)
    print(
        json.dumps(
            dict(
                bytes=len(raw),
                sha=sha(raw),
                preview=data["preview"],
                heads=len(data["book"]["rows"]),
                images=len(data["book"]["art"]),
            )
        )
    )
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--release", nargs=2, metavar=("PUBLIC_SHA", "DESCRIPTORS_SHA"))
    args = parser.parse_args()
    if args.layout == bool(args.release):
        parser.error("Specify exactly one mode")
    os.umask(0o077)
    render_archive(*(args.release or []))


if __name__ == "__main__":
    main()
