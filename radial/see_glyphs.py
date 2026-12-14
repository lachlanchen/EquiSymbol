"""Insert a photograph directly into a typed turn. Preserve visual positions with no spelling."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

from .glyph_input import Part, assemble, digest
from .stream_folio import png, Folio
from . import stream_auto_input as auto


def run(layer, parts, output, *, packet=False, individual=False):
    if not parts or len(parts) > 256:
        raise ValueError("Use 1 to 256 parts")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a fresh directory")
    sequence = assemble(layer, parts)
    files = layer.export(sequence, packet=packet)
    page = sequence.visual
    if individual:
        files.update({f"glyph-{i:04}.png": png(c.original()) for i, c in enumerate(page.cells)})
    frames = [b for name, b in sorted(files.items()) if name.startswith("input-")]
    if Folio.join(frames) != page:
        raise ArithmeticError("Frame changed")
    index = dict(
        schema="pictures/1",
        cells=len(page),
        visual=page.fingerprint,
        parts=sequence.index,
        files={k: digest(b) for k, b in files.items()},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as root:
        out = Path(root) / "out"
        out.mkdir()
        for k, b in files.items():
            (out / k).write_bytes(b)
        (out / "index.json").write_text(
            json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        out.rename(output)
    return index


def main():
    import cv2
    import torch

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("image", "text", "stream", "frame", "glyph"):
        parser.add_argument("--" + k, dest="parts", action=Part, metavar=k.upper())
    parser.add_argument("--packet", action="store_true", help="Also write an EquiSymbol packet")
    parser.add_argument(
        "--individual", action="store_true", help="Save a separate RGBA PNG per position"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    try:
        index = run(auto.load(), **vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: index[k] for k in ("cells", "visual", "files")}))


if __name__ == "__main__":
    main()
