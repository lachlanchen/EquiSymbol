"""Ask for a complete answer span on a single visible sheet.

A text or glyph question can accompany a passage. With no separate
question, supply the page as it should be read, with the question on it.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from . import language
from .visible_reply import Carrier
from .visual_dialogue import ink, page_phase

STYLES = ("proportional", "fixed_cells")
MAX = 16_000_000


def _assemble(page, question, layout):
    """Both named and unnamed marks can enter a single plane.

    Only a physically invertible spelling can be set in a different font.
    Leave an unrecognized drawing or positioned image at native resolution.
    """
    if layout not in STYLES:
        raise ValueError("Use proportional or fixed_cells")
    a = page.read()
    if question is None:
        return a.picture(), "provided"
    b = question.read()
    # A positioned source is never converted into a string of its proposals.
    if a.page is None and b.page is None:
        v, q = a.spelling(), b.spelling()
        if v is not None and q is not None:
            from research.twin_print import draw

            if len(v) + len(q) > 8192:
                raise ValueError("Split long passages before reading")
            try:
                return draw.page(v, q, layout), layout
            except ValueError:
                # A marked symbol outside this font still has a visual route.
                pass
    top, bottom = a.picture(), b.picture()
    size = max(top.width, bottom.width), top.height + bottom.height + 32
    if size[0] * size[1] > MAX:
        raise ValueError("Use a smaller source or split the question")
    paper = Image.new("RGB", size, "white")
    paper.paste(top, (0, 0))
    paper.paste(bottom, (0, top.height + 32))
    return paper, "stacked"


def _prepare(model, passage, question, layout, spacing):
    if not isinstance(spacing, bool):
        raise TypeError("Choose spacing=True or spacing=False")
    parts = {"page": model.see(passage)}
    if question is not None:
        parts["question"] = model.see(question)
    page, style = _assemble(parts["page"], parts.get("question"), layout)
    if page.width * page.height > MAX:
        raise ValueError("Use a page within 16 megapixels")
    if style == "provided" and "page.bin" in parts["page"].files:
        sheet = parts["page"]
    else:
        sheet = model.see(page)
        parts["sheet"] = sheet
    actual = sheet.image
    if actual.size != page.size or actual.tobytes() != page.tobytes():
        raise ArithmeticError("A mark moved before layout")
    if spacing:
        shown, inverse = page_phase.project(actual, "flow")
        if inverse.recover(shown).tobytes() != actual.tobytes():
            raise ArithmeticError("Could not recover the printed input")
    else:
        shown, inverse = actual, None
    info = dict(
        layout=style,
        sheet=ink.visual_hash(actual),
        shown=ink.visual_hash(shown),
        spacing=asdict(inverse) if inverse else None,
    )
    return parts, actual, shown, info


def read(
    model,
    passage,
    question=None,
    *,
    layout="proportional",
    spacing=True,
    arm="plane",
    shortest=False,
):
    """Write a short answer on the same model used by language.Model.ask.

    A fixed instruction asks for a span. The vocabulary remains open.
    The model can write unsupported words or stop without answering.
    """
    if arm not in ("plane", "original") or not isinstance(shortest, bool):
        raise ValueError("Choose original or plane and a boolean shortest")
    from . import reading_recipes
    from .visual_dialogue import answer_extent as extent, ink_writer, reading_edition

    with model._lock:
        parts, sheet, shown, info = _prepare(model, passage, question, layout, spacing)
        with reading_recipes.writer(model._writers.app, arm) as engine:
            request = extent.request(engine.proc, shown, first=shortest)
            (result,) = ink_writer.write(engine.net, [request], limit=extent.LIMIT)
            system = dict(engine.about)
        display, boxes = reading_edition.printed(result.displayed)
        raw = Carrier.make(lexicon(), result.raw.strip_labels())
        files = {
            "answer.png": display,
            "answer.eqg": result.displayed.payload,
            "decisions.eqg": raw.payload,
            "sheet.png": png(sheet),
            "view.png": png(shown),
        }
        info.update(
            operation="passage",
            writer=arm,
            system=system,
            boxes=boxes,
            instruction=extent.FIRST if shortest else extent.WHOLE,
            positions=request.planes[0].length,
            limit=extent.LIMIT,
            **result.record(),
        )
        return language._reply(info, files, parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Literal passage")
    source.add_argument("--source", type=Path, help="Page image, EQG or saved source")
    q = parser.add_mutually_exclusive_group()
    q.add_argument("--question", help="Type a question or leave it on the source")
    q.add_argument("--question-file", type=Path)
    parser.add_argument("--layout", choices=STYLES, default=STYLES[0])
    parser.add_argument("--original-spacing", action="store_true")
    parser.add_argument("--arm", choices=("plane", "original"), default="plane")
    parser.add_argument("--shortest", action="store_true")
    parser.add_argument("--device", choices=("0", "1"), default="0")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    if a.out.exists():
        parser.error("Use a new output folder")
    with language.open_model(a.device, folder=a.folder) as model:
        response = read(
            model,
            a.source if a.source is not None else a.text,
            a.question_file if a.question_file is not None else a.question,
            layout=a.layout,
            spacing=not a.original_spacing,
            arm=a.arm,
            shortest=a.shortest,
        )
        response.save(a.out)
        print(response.text)
        print(f"Stop {response.stop}  Files {a.out}")


if __name__ == "__main__":
    main()
