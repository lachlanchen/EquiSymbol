"""Read an answer twice. Only visible output, never a token prefix, crosses passes."""

from PIL import Image

from . import ink, page_phase, prompt

FIRST = "Answer the printed question with the shortest matching span in the passage. Output only the answer, as printed."
WHOLE = FIRST.replace("shortest", "complete")
PAGE = 2560
DRAFT = 384
LIMIT = 128


def sheet(page):
    """Retain the original arrangement for undo, even if the model resizes it."""
    shown, recipe = page_phase.project(page, "flow")
    if recipe.recover(shown).tobytes() != page.tobytes():
        raise ValueError("The original image must survive intact")
    return shown


def visible(folio):
    actual = folio.strip_labels()
    if not len(actual):
        return Image.new("RGB", (128, 96), "white")
    return ink.compose(actual)


def request(proc, prepared, *, first=False, written=None):
    if first and written is not None:
        raise ValueError("A first reading has no earlier answer")
    pictures = [prompt.Plane.prepare(proc, prepared, PAGE)]
    if written is not None:
        pictures.append(prompt.Plane.prepare(proc, visible(written), DRAFT))
    content = [None] * len(pictures) + [FIRST if first else WHOLE]
    ids = prompt.script(proc.tokenizer, content, [v.length for v in pictures])
    return prompt.Prompt(tuple(ids), tuple(pictures))


def position_error(read, gold):
    """Classify a physical reading after eligibility and normalization."""
    if not gold:
        raise ValueError("An annotated span cannot be empty")
    if not read:
        return "empty"
    if read == gold:
        return "right"
    if gold.startswith(read):
        return "prefix"
    if gold.endswith(read):
        return "suffix"
    if read in gold:
        return "interior"
    if gold in read:
        return "long"
    return "other"
