"""One visible interface for images, EQG carriers, native token IDs and typed text."""

from dataclasses import dataclass
from PIL import Image, ImageDraw
import json
from radial.ilm.tokens import Pieces
from radial.stream_folio import png
from equisymbol.visual_dialogue import ink, reading


@dataclass
class Surface:
    picture: Image.Image
    adaptive: bool

    @classmethod
    def photo(cls, value, layout="auto"):
        picture = ink.photo(value)
        if layout not in ("auto", "form", "camera"):
            raise ValueError("Choose auto, form or camera layout")
        on_grid = picture.width == 1024 and picture.height % 32 == 0
        return cls(picture, layout == "camera" or (layout == "auto" and not on_grid))

    @classmethod
    def typed(cls, value, fixed=False):
        from research.twin_print.draw import tile

        if not isinstance(value, str) or not value.strip() or len(value) > 4096:
            raise ValueError("Type from 1 to 4096 characters")
        font = "fixed_cells" if fixed else "proportional"
        return cls(_lines(tile(ch, font) for ch in value), False)

    @classmethod
    def tokens(cls, ids, fixed=False):
        return cls.typed(Pieces.native(ids).text, fixed=fixed)

    @classmethod
    def glyphs(cls, value):
        visible = reading.opaque(value)

        def marks():
            for cell in visible.cells:
                source = Image.frombytes("RGBA", (cell.width, cell.height), cell.rgba)
                out = Image.new("RGB", source.size, "white")
                out.paste(source, (0, 0), source.getchannel("A"))
                if cell.height != 32:
                    out = out.resize(
                        (max(1, round(32 * cell.width / cell.height)), 32),
                        Image.Resampling.LANCZOS,
                    )
                yield out

        return cls(_lines(marks()), False)


def _lines(tiles):
    x = y = 0
    positions = []
    for tile in tiles:
        if tile.height != 32 or not 0 < tile.width <= 1024:
            raise ValueError("Use marks narrower than one line")
        if x + tile.width > 1024:
            y += 32
            x = 0
        if y + 32 > 8192:
            raise ValueError("Split the source into shorter passages")
        positions.append((tile, (x, y)))
        x += tile.width
    if not positions:
        raise ValueError("Empty request")
    image = Image.new("RGB", (1024, y + 32), "white")
    for tile, xy in positions:
        image.paste(tile, xy)
    return image


def highlight(image, answer):
    out = image.convert("RGB").copy()
    if answer.span is not None:
        draw = ImageDraw.Draw(out, "RGBA")
        a, b = answer.span
        for x, y, z, h in answer.passage[a:b]:
            draw.rectangle((x, y, z - 1, h - 1), fill=(19, 180, 156, 49))
            draw.line((x, h - 2, z - 1, h - 2), fill=(1, 103, 112, 255), width=2)
    return out


def ask(net, source, question=None):
    return net.read(
        source.picture,
        question.picture if question else None,
        auto=(source.adaptive, question.adaptive if question else False),
    )


def files(source, question, answer, weights):
    receipt = answer.record()
    receipt.update(
        appearance="source pixels",
        model=weights,
        layout=[source.adaptive, question.adaptive if question else None],
    )
    artifacts = {
        "source.png": png(source.picture),
        "selection.png": png(highlight(source.picture, answer)),
        "positions.json": (
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf8"),
    }
    if question is not None:
        artifacts["question.png"] = png(question.picture)
    if answer.status == "complete":
        artifacts.update({"answer.png": answer.png, "answer.eqg": answer.eqg})
    return artifacts
