"""A reader whose only two scores always refer to physical addresses.

The sheet supplies either a passage with a question or distinct panels
separated by blank lines. In both cases return original strokes and EQG.
"""

from dataclasses import dataclass
from typing import Literal
from .ink_span import camera, answer
from .branches import optics, runtime


def layout(page) -> Literal["interval", "panel"]:
    """Identify the two supported printed layouts without using metadata.

    On a panel form, consecutive fields have at least one entire row of
    whitespace between them. A continuous labelled page needs no gutter.
    A blanked-out body or question can leave an extra gap in the latter.
    """
    lines = optics.fields(camera.gray(page))
    if 4 <= len(lines) <= 8:
        return "panel"
    if len(lines) > 8:
        raise ValueError("Too many separate fields")
    return "interval"


@dataclass(frozen=True)
class Reply:
    layout: str
    record: dict
    packet: bytes | None
    image: bytes | None

    @property
    def status(self):
        return self.record["status" if self.layout == "interval" else "stop"]

    @property
    def boxes(self):
        if self.status != "complete":
            return []
        if self.layout == "panel":
            return self.record["source_boxes"]
        i, j = self.record["span"]
        return self.record["passage"][i:j]


class Reader:
    """One instance of the optical bank, one language state, two endpoints."""

    def __init__(self, model):
        self.model = model
        self.choices = runtime.Reader(model, "full")

    @classmethod
    def restore(cls, eye_path, eye_pin, language_path, language_pin, device="cpu"):
        return cls(
            answer.Model.restore(eye_path, eye_pin, language_path, language_pin, device)
        )

    def quote(self, page, question=None, *, auto=False):
        """The optional second image supplies only the question."""
        z = self.model.read(page, question, auto=auto)
        return Reply("interval", z.record(), z.eqg, z.png)

    def choose(self, page, *, hide="none"):
        z = self.choices.read(page, hide=hide)
        return Reply("panel", z.record, z.payload, z.image)

    def read(self, page):
        """Read one standard form. The input is a PIL image of the whole page."""
        if layout(page) == "panel":
            return self.choose(page)
        return self.quote(page)
