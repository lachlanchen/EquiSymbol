"""Build one sequence of visible cells, in argument order.

Give --text a string, --image a page, --glyph a single drawing, --frame an
exported PNG frame, or --stream an earlier HTML page or EquiSymbol packet.
No separator is inserted between parts. Use --packet for a second, encoded
copy. Only the visual content goes into subsequent picture models.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from .stream_folio import Folio, Glyph
from .stream_ink_sheet import sheet, unpack

CAMERA = "515da897eacd3c3e1fbceea3bf7cfa57f3f39b8c3022e19043d7d9ba517e603c"
DIRECTORY = Path("evidence/stream-v1/open-print/crop-only")
PROTOCOL = "80392bf4868c648669e935e0e4ab63792c16048ecc3c11ed763664c683371ca3"
ORIGINAL = "37d22d032305b9718f12c43d95f5e96a3c1ea62c51595227b7327d70a561f184"


def digest(b):
    return sha256(b).hexdigest()


def select(pin, root=None):
    from .stream_selection_base import ROOT, asset

    if not pin:
        raise ValueError("Supply the camera verification SHA-256")
    root = ROOT if root is None else Path(root).resolve()
    record = json.loads(asset(root, DIRECTORY / "result.json", pin).read_bytes())
    binding = record["bindings"]
    camera = binding["files"]["radial/stream_image_input.py"]
    asset(root, "radial/stream_image_input.py", camera)
    if binding["protocol"] != PROTOCOL or binding["original"] != ORIGINAL:
        raise ValueError("Unexpected camera comparison")
    alternatives = []
    for mode in ("compact", "line"):
        rows = record["counts"][mode]
        if set(rows) != {"scalar", "detect"}:
            raise ValueError("Incomplete camera experiment")
        if all(item["pages"] == item["exact"] == 490 for item in rows.values()) and (
            record["warm"][mode]["median"] <= record["warm"]["original"]["median"]
        ):
            alternatives.append(mode)
    choice = min(alternatives, key=lambda k: record["cold"][k]["model_bytes"], default="original")
    if record["choice"] != choice:
        raise ValueError("Camera selection failed replay")
    return choice


def as_glyph(png):
    """Use a supplied, already isolated drawing without optical changes."""
    if not isinstance(png, bytes) or not 0 < len(png) <= 24 << 20:
        raise ValueError("One image of up to 24 MiB required")
    with Image.open(BytesIO(png)) as src:
        if src.width * src.height > 16_000_000 or getattr(src, "n_frames", 1) != 1:
            raise ValueError("Supply one picture of up to 16 megapixels")
        return Glyph.from_image(ImageOps.exif_transpose(src))


@dataclass(frozen=True)
class Sequence:
    """Pass only visual to a model. The index describes how to find a crop."""

    visual: Folio
    index: tuple[dict, ...]

    def __post_init__(self):
        left = 0
        if not 1 <= len(self.visual) <= 4096 or self.visual.strip_labels() != self.visual:
            raise ValueError("Require 1 to 4096 anonymous cells")
        for item in self.index:
            right = item["stop"]
            if item["start"] != left or not left < right <= len(self.visual):
                raise ValueError("Unexpected source addresses")
            if self.visual.take(range(left, right)).fingerprint != item["visual"]:
                raise ValueError("Part and cell pictures do not agree")
            left = right
        if left != len(self.visual):
            raise ValueError("Omitted cells")


class GlyphInput:
    """Calling the layer on any mixture of source types returns a Folio."""

    def __init__(self, *, release=None, device="cpu"):
        self.release = CAMERA if release is None else release
        self.device = device

    @cached_property
    def shaper(self):
        from .stream_shaping import Shaper

        return Shaper()

    @cached_property
    def route(self):
        return select(self.release)

    @cached_property
    def camera(self):
        if self.route == "original":
            from .stream_open_print import OpenPrint

            return OpenPrint.load(illustrated=True, device=self.device)
        from .stream_image_input import ImageInput

        return ImageInput.load(illustrated=True, device=self.device, compact=self.route == "compact")

    @cached_property
    def symbols(self):
        from .stream_selection_base import lexicon

        return lexicon()[1]

    def unpack(self, data):
        if data.startswith(b"<"):
            return unpack(data)
        from .stream_exchange import loads

        return self.symbols.read(loads(data, self.symbols)).cells.strip_labels()

    def part(self, value):
        if isinstance(value, str):
            if not 1 <= len(value) <= 4096:
                raise ValueError("Use text of 1 to 4096 scalar positions within a part")
            item = self.shaper(value)
            return item.cells, dict(kind="text", offsets=item.offsets)
        if isinstance(value, Glyph):
            return Folio((value.anonymous(),)), dict(kind="glyph")
        if isinstance(value, Folio):
            return value.strip_labels(), dict(kind="stream")
        if not isinstance(value, bytes) or not 0 < len(value) <= 24 << 20:
            raise ValueError("Supply text, a photo up to 24 MiB, a Folio or a Glyph")
        with Image.open(BytesIO(value)) as photo:
            if photo.width * photo.height > 32_000_000 or getattr(photo, "n_frames", 1) != 1:
                raise ValueError("Supply one page of up to 32 megapixels")
            size = ImageOps.exif_transpose(photo).size
        capture = self.camera.observe(value)
        view = capture.view(regions=True)
        if self.route == "original":
            turns = int(capture.capture.view.orientation.turns)
            skew = float(capture.capture.view.deskew)
        else:
            turns = capture.turns
            skew = capture.skew
        if len(view.visual) != len(view.boxes) or len(view.visual) != len(view.origins):
            raise ArithmeticError("Address mismatch")
        for b, i in zip(view.boxes, view.origins, strict=True):
            if b is None:
                if i is None:
                    raise ArithmeticError("Inserted picture missing its rectangle")
                continue
            x, y, r, t = b
            if not (0 <= x < r <= size[0] and 0 <= y < t <= size[1]):
                raise ArithmeticError("Picture outside source")
        return view.visual.strip_labels(), dict(
            kind="image",
            mode=self.route,
            release=self.release,
            source=digest(value),
            size=size,
            turns=turns,
            skew=skew,
            boxes=view.boxes,
            origins=view.origins,
        )

    def inspect(self, *values):
        if not 1 <= len(values) <= 256:
            raise ValueError("Supply 1 to 256 parts")
        images = []
        refs = []
        total = 0
        for value in values:
            part, info = self.part(value)
            total += sum(g.width * g.height for g in part.cells)
            if not len(part) or len(part) + len(images) > 4096 or total > 32_000_000:
                raise ValueError("Nonempty parts must fit in 4096 cells and 32 megapixels")
            refs.append(
                dict(**info, start=len(images), stop=len(images) + len(part), visual=part.fingerprint)
            )
            images.extend(part.cells)
        return Sequence(Folio(tuple(images)), tuple(refs))

    def __call__(self, *values):
        return self.inspect(*values).visual

    def export(self, entry, *, packet=False):
        page = entry.visual
        doc = sheet(page)
        frames = list(page.pages(columns=16))
        if unpack(doc) != page or Folio.join(frames) != page:
            raise ArithmeticError("Export changed a picture")
        files = {"input.html": doc, **{f"input-{i:03}.png": b for i, b in enumerate(frames)}}
        if packet:
            from .stream_exchange import dumps

            data = dumps(self.symbols.encode(page))
            if self.unpack(data) != page:
                raise ArithmeticError("Encoding changed a picture")
            files["input.eqg"] = data
        return files


class Part(argparse.Action):
    def __call__(self, parser, ns, values, option_string=None):
        key = option_string
        if self.dest != "parts":
            prefix = "--" + self.dest
            key = "--" + (key[len(prefix) :].removeprefix("-") or "text")
        values = [*(getattr(ns, self.dest, None) or ()), (key, values)]
        setattr(ns, self.dest, values)


def assemble(engine, parts):
    if not parts or len(parts) > 256:
        raise ValueError("Supply 1 to 256 parts")
    values = []
    budget = 64 << 20
    for key, v in parts:
        if key == "--text":
            values.append(v)
        else:
            with Path(v).open("rb") as f:
                data = f.read(budget + 1)
            budget -= len(data)
            if budget < 0:
                raise ValueError("Use inputs totalling at most 64 MiB")
            if key == "--stream":
                values.append(engine.unpack(data))
            elif key == "--frame":
                values.append(Folio.read(data))
            elif key == "--glyph":
                values.append(as_glyph(data))
            elif key == "--image":
                values.append(data)
            else:
                raise ValueError("Unknown source")
    return engine.inspect(*values)


def execute(parts, output, *, release=None, device="cpu", packet=False):
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if not parts or len(parts) > 256:
        raise ValueError("Supply 1 to 256 parts")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a fresh directory")
    engine = GlyphInput(release=release, device=device)
    entry = assemble(engine, parts)
    files = engine.export(entry, packet=packet)
    result = dict(
        schema=1,
        visual=entry.visual.fingerprint,
        cells=len(entry.visual),
        parts=entry.index,
        files={f: digest(b) for f, b in files.items()},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        saved = Path(tmp) / "input"
        saved.mkdir()
        for f, data in files.items():
            (saved / f).write_bytes(data)
        (saved / "index.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        saved.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("text", "image", "glyph", "frame", "stream"):
        parser.add_argument("--" + name, action=Part, dest="parts", metavar=name.upper())
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--release", help="SHA-256 of the camera comparison")
    parser.add_argument("--packet", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    try:
        result = execute(**vars(parser.parse_args()))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: result[k] for k in ("cells", "visual", "files")}, allow_nan=False))


if __name__ == "__main__":
    main()
