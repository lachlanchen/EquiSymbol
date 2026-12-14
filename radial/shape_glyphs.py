"""Print a passage into unlabelled glyphs, preserving contextual forms and ligatures.

Use --pictures-only for a packet with only image files and a reviewable HTML
sheet. In either mode the original text stays on the sender. Feed the HTML,
EQG or numbered frames directly to radial.read_glyphs.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from .stream_folio import Folio
from .stream_ink_sheet import sheet, unpack
from .stream_shaping import Shaper, versions


def export(value, pictures_only=False, columns=16):
    raw = value.cells
    if not 1 <= len(raw) <= 4096:
        raise ValueError("Choose a passage with up to 4,096 visible cells")
    pictures = list(raw.pages(columns=columns))
    html = sheet(raw)
    if Folio.join(pictures) != raw or unpack(html) != raw:
        raise ArithmeticError("A mark changed on the printed page")
    files = {f"page-{i:03}.png": data for i, data in enumerate(pictures)}
    files["page.html"] = html
    if not pictures_only:
        from .stream_selection_base import lexicon
        from .stream_exchange import loads, dumps

        _, joint = lexicon()
        data = dumps(joint.encode(raw))
        if joint.read(loads(data, joint)).cells.strip_labels() != raw:
            raise ArithmeticError("A mark changed in the stream")
        files["page.eqg"] = data
    return files


def prepare(text, *, size=28, pictures_only=False, columns=16):
    if len(text) > 4096:
        raise ValueError("Choose a passage up to 4,096 scalars")
    shaped = Shaper(size)(text)
    result = export(shaped, pictures_only=pictures_only, columns=columns)
    return result, dict(
        schema=1,
        layout=versions(),
        fonts=shaped.fonts,
        size=size,
        scalars=len(text),
        graphemes=shaped.graphemes,
        font_glyphs=shaped.glyphs,
        cells=len(shaped.cells),
        right_to_left_cells=shaped.rtl_cells,
        visual=shaped.fingerprint,
        files={k: sha256(data).hexdigest() for k, data in result.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--text")
    choice.add_argument("--file", type=Path, help="UTF-8 source")
    p.add_argument("--pictures-only", action="store_true")
    p.add_argument("--columns", type=int, default=16)
    p.add_argument("--size", type=int, default=28, help="Font size in pixels before normalization")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    target = args.output
    if target.exists() or target.is_symlink():
        p.error("Choose a new output directory")
    if args.file:
        with args.file.open("rb") as f:
            data = f.read(4 * 4096 + 1)
        if len(data) > 4 * 4096:
            p.error("Input too long")
        text = data.decode("utf-8")
    else:
        text = args.text
    try:
        files, report = prepare(
            text, size=args.size, pictures_only=args.pictures_only, columns=args.columns
        )
    except (RuntimeError, ValueError) as e:
        p.error(str(e))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "shaped"
        out.mkdir()
        for key, payload in files.items():
            (out / key).write_bytes(payload)
        out.rename(target)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
