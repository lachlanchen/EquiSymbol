"""Select the presentation of a single printed question before generating."""

from hashlib import sha256

from radial.stream_visual_slots import HOME
from .visual_dialogue import printed_question as print_reader, print_page

WEIGHTS = HOME / "models/glyph-stream/print-choice/selector.npz"
DIGEST = "9dcde07f5e01458fc13472df085506ea6267fb775d8f1b08ea3b0a4696c5b610"
MODES = (*print_reader.VIEWS, "choice")


def camera(mode, eye):
    """Keep original pixels and positions whatever view the language model reads."""
    if mode not in MODES:
        raise ValueError("Choose photo, marks, together or choice")
    selector = None
    if mode == "choice":
        if sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Unexpected print selector")
        selector = print_reader.Selector.load(WEIGHTS)
    return print_page.Camera(mode, selector=selector, eye=eye)


def parameter_count(camera):
    """Number of fitted scalar values on top of the original line camera."""
    sel = camera.selector
    return (
        0
        if sel is None
        else sum(v.size for v in (sel.mean, sel.std, sel.weights, sel.bias))
    )
