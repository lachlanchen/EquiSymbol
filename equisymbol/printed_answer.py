"""Read a picture and send only the selected glyphs and their original addresses.

Call extract with a loaded Leaf desk, compressed picture bytes and a question
(text, a token sequence, EQG bytes or a PIL picture). No transcription, externally
supplied line boxes or prior packet are required.
"""

from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace
import torch
from . import leaf, camera_intervals
from .ink_span.answer import Answer


@dataclass(frozen=True)
class Reading:
    answer: Answer
    boxes: list
    adaptive: tuple[bool, bool]
    frame: float
    model: float
    delivery: float


@torch.inference_mode()
def extract(desk, encoded, question):
    """Return an Answer with the original pixels, even for unencoded characters.

    Durations in seconds. Model includes site detection and selection through
    the final synchronized interval. Delivery makes, draws and verifies the
    actual returned tape. The caller keeps the input page.
    """
    start = perf_counter()
    page = leaf.surface(leaf.photo(encoded), True)
    ask = leaf.surface(question, True)
    modes = (page.adaptive, ask.adaptive)
    net = desk.adaptive
    if (
        net is None
        or net.optical is not desk.reader.model.optical
        or net.language is not desk.reader.model.language
    ):
        raise ValueError("This reader needs the original photograph adapter")
    device = net.language.directions.device
    ready = perf_counter()
    passage = camera_intervals.scan(net, page.picture, page.adaptive)
    prompt = camera_intervals.scan(net, ask.picture, ask.adaptive)
    decided = None

    def stop():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    def decide(source, query):
        nonlocal decided
        selection = net.language.passage(source, query)
        decided = stop()
        return selection

    # draw asks for one interval only after both fields have passed its bounds.
    result = camera_intervals.draw(
        SimpleNamespace(language=SimpleNamespace(passage=decide)),
        page.picture,
        passage,
        prompt,
        None,
    )
    if decided is None:
        decided = stop()
    chosen = result.passage[slice(*result.span)] if result.span else []
    if result.status == "complete":
        if not chosen:
            raise ArithmeticError("Empty answer")
        leaf.check_answer(page.picture, chosen, result.png, result.eqg, result.places)
    done = perf_counter()
    return Reading(
        result, chosen, modes, ready - start, decided - ready, done - decided
    )
