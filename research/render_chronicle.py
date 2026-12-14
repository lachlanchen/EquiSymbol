"""A static, versioned print edition of the Commons input witnesses.

The rasterizer sees only a new tree of anonymous shapes. Processing
instructions, namespaces, references, names and style sheets never cross
the boundary. The archive carries the original links outside the pictures.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from io import BytesIO
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cairosvg
from defusedxml import ElementTree as Safe
from PIL import Image, ImageOps, __version__ as PILLOW

from research import chronicle_sources as src

STUDY = "0a9f82e59751eed6ed175aaadb0fe383d3d93951f55c469c69818a72c0f11d34"
UNI = "f7a48b2b545acfaa77b2d607ae28747404ce02baefee16396c5d2d7a8ef34b5e"
LICENSE = "e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96"
STORE = src.CACHE.parent
EDITION = STORE / "plates"
RECEIPT = src.PUBLIC / "plates.json"
IM = 128
SVG = "http://www.w3.org/2000/svg"
ATTR = set("viewBox width height transform d points cx cy r rx ry x y x1 y1 x2 y2".split())
STYLE = set(
    "fill stroke stroke-width stroke-dasharray stroke-dashoffset opacity fill-opacity stroke-opacity stroke-linecap stroke-linejoin stroke-miterlimit fill-rule visibility display color".split()
)
GEOMETRY = {"path", "g", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
IGNORE = {"defs", "metadata", "namedview", "title", "desc"}
ACTIVE = {
    "script",
    "style",
    "foreignObject",
    "iframe",
    "audio",
    "video",
    "animate",
    "animateTransform",
    "animateMotion",
    "set",
    "image",
    "use",
}
LENGTH = re.compile(r"([0-9.]+)(px|pt|cm|mm|in)?\Z")


class Unsupported(ValueError):
    """A source that needs more than the supported static shape subset."""


def size(s):
    m = LENGTH.fullmatch((s or "").strip())
    if not m:
        raise Unsupported("no absolute viewport")
    return (
        float(m[1]) * {None: 1, "px": 1, "pt": 4 / 3, "cm": 96 / 2.54, "mm": 96 / 25.4, "in": 96}[m[2]]
    )


def local(tag):
    return tag.split("}")[-1]


def clean(root, tag):
    node = ET.Element(tag)
    props = {k: v.strip() for k, v in root.attrib.items() if k in ATTR | STYLE}
    if set(root.attrib) & {"clip-path", "mask", "filter", "class"}:
        raise Unsupported("unsupported reference or style")
    for part in root.get("style", "").split(";"):
        k, _, v = part.strip().partition(":")
        k = k.strip()
        if k in STYLE:
            props[k] = v.strip()
        elif k in ("clip-path", "mask", "filter") and v.strip() != "none":
            raise Unsupported("unsupported reference or style")
    for k, v in props.items():
        if not re.fullmatch(r"[#A-Za-z0-9.,\s%()+\-]*", v) or "url" in v.lower():
            raise Unsupported("unsupported attribute")
        node.set(k, v)
    for child in root:
        name = local(child.tag)
        if name in IGNORE:
            continue
        if name == "text" and not "".join(child.itertext()).strip():
            continue
        if name not in GEOMETRY or child.tag not in (name, "{" + SVG + "}" + name):
            raise Unsupported("unsupported visible node " + name[:24])
        node.append(clean(child, name))
    return node


def static_tree(raw):
    if len(raw) > 3_000_000 or re.search(rb"<\?xml-stylesheet", raw, re.I):
        raise Unsupported("oversize or linked document")
    in_root = Safe.fromstring(raw)
    if in_root.tag not in ("svg", "{" + SVG + "}svg"):
        raise Unsupported("no svg root")
    for v in in_root.iter():
        if local(v.tag) in ACTIVE:
            raise Unsupported("not a static path design")
        for k, value in v.attrib.items():
            name = local(k).lower()
            if name.startswith("on") or (name in ("href", "src", "base") and not value.startswith("#")):
                raise Unsupported("active or external reference")
            if "url(" in value.lower() and not re.fullmatch(r"url\(#[\w-]+\)", value):
                raise Unsupported("referenced paint")
    root = clean(in_root, "svg")
    view = root.get("viewBox")
    if view is None:
        width, height = size(root.get("width")), size(root.get("height"))
        root.set("viewBox", f"0 0 {width:.12g} {height:.12g}")
    else:
        _, _, width, height = map(float, re.split(r"[\s,]+", view.strip()))
    if not all(0 < d <= 1e6 and math.isfinite(d) for d in (width, height)):
        raise Unsupported("unusable viewport")
    root.set("width", str(IM))
    root.set("height", str(IM))
    root.set("xmlns", SVG)
    root.set("preserveAspectRatio", "xMidYMid meet")
    return ET.tostring(root), root.get("viewBox")


def paint(raw):
    static, view = static_tree(raw)
    png = cairosvg.svg2png(bytestring=static, background_color="#ffffff", unsafe=False)
    pic = Image.open(BytesIO(png)).convert("L")
    box = ImageOps.invert(pic).getbbox()
    if pic.size != (IM, IM) or box is None or pic.getextrema()[0] > 192:
        raise Unsupported("empty or faint")
    buf = BytesIO()
    pic.save(buf, format="PNG", compress_level=9)
    data = buf.getvalue()
    x, y, w, h = box
    return dict(
        png=src.sha(data),
        raster=src.sha(pic.tobytes()),
        bytes_png=len(data),
        view=view,
        box=list(box),
        edge=min(x, y, IM - w, IM - h) == 0,
    ), data


def read_unihan():
    orig = (STORE / "unicode/Unihan.zip").read_bytes()
    lic = (STORE / "unicode/license.txt").read_bytes()
    if src.sha(orig) != UNI or src.sha(lic) != LICENSE:
        raise ValueError("Expected Unicode 17.0 edition and licence")
    table = defaultdict(dict)
    with ZipFile(BytesIO(orig)) as z:
        for file in ("Unihan_Readings.txt", "Unihan_Variants.txt"):
            for raw in z.open(file):
                if not raw.startswith(b"U+"):
                    continue
                u, k, v = raw.decode().rstrip("\r\n").split("\t")
                key = chr(int(u[2:], 16))
                if k in ("kMandarin", "kDefinition"):
                    table[key][k] = v
                if k in ("kSimplifiedVariant", "kTraditionalVariant"):
                    table[key][k] = sorted(set(chr(int(p[2:].split("<")[0], 16)) for p in v.split()))
    return table, lic


def aliases(table, heads):
    # Invert both relations over all Unihan, including non-enrolled traditional forms.
    names = defaultdict(set)
    for char, d in table.items():
        for s in d.get("kSimplifiedVariant", []):
            names[s].add(char)
        for t in d.get("kTraditionalVariant", []):
            names[char].add(t)
    out = defaultdict(list)
    for s, ts in sorted(names.items()):
        if len(ts) == 1 and s not in heads and ts <= heads:
            out[next(iter(ts))].append(s)
    return out


def frozen(pin):
    if not pin or src.sha(RECEIPT.read_bytes()) != pin:
        raise ValueError("Different collection")
    data = src.unpack(RECEIPT)
    if data["study"] != STUDY or data["renderer"] != src.sha(Path(__file__).read_bytes()):
        raise ValueError("Wrong renderer")
    return data


def png(sha):
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Invalid image address")
    data = (EDITION / (sha + ".png")).read_bytes()
    if src.sha(data) != sha:
        raise ValueError("Wrong image")
    return data


def edition(pin):
    if (
        not __debug__
        or src.sha((src.PUBLIC / "comparison.md").read_bytes()) != STUDY
        or src.sha((src.PUBLIC / "sources.md").read_bytes()) != src.PLAN
    ):
        raise ValueError("Need original study")
    verified = src.CACHE / "verified.json"
    if not pin or src.sha(verified.read_bytes()) != pin:
        raise ValueError("Require verified publisher hashes")
    files = src.unpack(verified)["files"]
    book = src.unpack(src.CACHE / "selection.json")
    assert [r["file"] for r in files] == [name for h in book["heads"] for name in h["names"]]
    EDITION.mkdir(parents=True, exist_ok=True)
    index = defaultdict(dict)
    reasons = Counter()
    for i, f in enumerate(files):
        if "reason" in f:
            reasons[f["reason"]] += 1
            continue
        assert f["license"] in ("Public domain", "CC0") and f["copyrighted"] == "False"
        raw = src.original(f)
        try:
            info, data = paint(raw)
        except Unsupported as e:
            reasons[str(e)] += 1
            f["reason"] = str(e)
            continue
        path = EDITION / (info["png"] + ".png")
        if not path.exists():
            path.write_bytes(data)
        assert png(info["png"]) == data
        f.update(info)
        index[f["head"]][f["stage"]] = i
    tally = Counter(map(len, index.values()))
    assert tally[3] + tally[2] >= 200 and tally[1] >= 30
    table, lic = read_unihan()
    extra = aliases(table, set(index))
    roster = []
    for head, refs in sorted(index.items()):
        fields = {k: table[head][k] for k in ("kMandarin", "kDefinition") if k in table[head]}
        roster.append(dict(head=head, aliases=extra[head], slots=refs, **fields))
    summary = dict(
        selected=len(book["heads"]),
        available=book["available"],
        files=len(files),
        used=sum(map(len, index.values())),
        rejected=dict(reasons),
        heads=len(roster),
        aliases=sum(map(len, extra.values())),
        readings=sum("kMandarin" in h for h in roster),
        glosses=sum("kDefinition" in h for h in roster),
        per_head=dict(tally),
        distinct=len(set(f["raster"] for f in files if "png" in f)),
        edge=sum(f.get("edge", False) for f in files),
        bytes=sum(f.get("bytes_png", 0) for f in files),
    )
    rec = dict(
        sha256=pin,
        study=STUDY,
        plan=src.PLAN,
        renderer=src.sha(Path(__file__).read_bytes()),
        source=src.sha(Path(src.__file__).read_bytes()),
        cairo=cairosvg.__version__,
        pillow=PILLOW,
        size=IM,
        unicode_archive=UNI,
        unicode_license=LICENSE,
        unicode_notice=lic.decode(),
        summary=summary,
        files=files,
        entries=roster,
    )
    src.save(RECEIPT, rec)
    print("plates", src.sha(RECEIPT.read_bytes()), summary, flush=True)


if __name__ == "__main__":
    edition(sys.argv[1])
