"""Prepare unlabelled paired training examples from full photographs without transcribing them."""

from __future__ import annotations
import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .paper import BookInput, KERNEL, COEFFICIENTS
from .views import Pair
from ..stream_ink_sheet import sheet


def encode(doc):
    return json.dumps(doc, sort_keys=True, ensure_ascii=False, allow_nan=False).encode() + b"\n"


def put(root, name, bytes_):
    with (root / name).open("xb") as file:
        file.write(bytes_)
    return sha256(bytes_).hexdigest()


def make(rows, output, limit=959):
    """Write anonymous pages plus an audit of original coordinates and omissions.

    Use a fresh destination. Any page without a valid group is counted as such.
    A nonphotograph or unreadable page raises an error before publication.
    """
    folder = Path(output)
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Use a fresh directory")
    folder.parent.mkdir(parents=True, exist_ok=True)
    layer = BookInput()
    records = []
    pages = []
    files = {}
    seen = set()
    with TemporaryDirectory(dir=folder.parent) as stage:
        root = Path(stage)
        for file in rows:
            with Path(file).open("rb") as f:
                raw = f.read((24 << 20) + 1)
            layout = layer.scan(raw)
            if layout.pixels in seen:
                raise ValueError("Duplicate page")
            seen.add(layout.pixels)
            paper = dict(
                source=sha256(raw).hexdigest(),
                rgba=layout.pixels,
                size=layout.image.size,
                vertical=layout.vertical,
                tilt=layout.tilt,
                preview=layout.preview,
                bands=layout.bands,
                chunks=[],
                counts=[sum(len(b[i]) for b in layout.bands) for i in range(2)],
                kept=[0, 0],
                groups=0,
            )
            for n, (a, b, ends) in enumerate(layout.paired(limit)):
                name = f"{layout.pixels}-{n}"
                fa, fb = name + "-phase.html", name + "-rate.html"
                files[fa] = put(root, fa, sheet(a))
                files[fb] = put(root, fb, sheet(b))
                spec = dict(id=name, source={"stream": fa}, other={"source": {"stream": fb}}, ends=ends)
                replay = Pair.read(json.loads(encode(spec)), root=root, layer=layer)
                if replay.first.source != a or replay.other.source != b or replay.links != ends:
                    raise ArithmeticError("Paired pixels did not survive the training interface")
                records.append(encode(spec))
                paper["kept"][0] += len(a)
                paper["kept"][1] += len(b)
                paper["groups"] += len(ends)
                paper["chunks"].append(name)
            pages.append(paper)
        if not pages:
            raise ValueError("No photographs")
        files["pages.jsonl"] = put(root, "pages.jsonl", b"".join(records))
        summary = dict(
            pages=len(pages),
            unpaired=sum(not p["chunks"] for p in pages),
            examples=len(records),
            groups=sum(p["groups"] for p in pages),
            measured=[sum(p["counts"][i] for p in pages) for i in range(2)],
            kept=[sum(p["kept"][i] for p in pages) for i in range(2)],
        )
        data = dict(
            filter=COEFFICIENTS, kernel=KERNEL, maximum=limit, pages=pages, summary=summary, files=files
        )
        pin = put(root, "geometry.json", encode(data))
        if folder.exists() or folder.is_symlink():
            raise FileExistsError("Output appeared")
        root.rename(folder)
    return dict(summary=summary, geometry=pin, course=files["pages.jsonl"])


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=959)
    args = p.parse_args()
    try:
        result = make(args.images, args.output, args.limit)
    except (ValueError, OSError) as e:
        p.error(str(e))
    print(encode(result).decode(), end="")
    if not result["summary"]["examples"]:
        p.error("No reliable paired cuts. See geometry.json for the unpaired bands.")


if __name__ == "__main__":
    main()
