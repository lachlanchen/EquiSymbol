"""A visual question, dialogue boundary and visible run feedback.

There is no numerical computation in this module. Mark identity at the intake
and the recurrent write are both recovered from the same paired pictures.
"""

from dataclasses import dataclass
import unicodedata
from equisymbol.answer_runs.tape import BARRIER, CONTEXT
from equisymbol.phrase_ink.alphabet import IM, MAX_MARKS

REQUEST = {
    "number": "Solve the math problem. Give only the final number, with no units or other words.",
    "work": "Solve the math problem. Write only numerical equations separated by semicolons, then a vertical bar and the final number. Use +, -, *, / and parentheses. No words or units.",
}
MODES = tuple(REQUEST)
VIEWS = ("typed", "picture")


def tidy(value):
    return " ".join(unicodedata.normalize("NFC", value).split())


@dataclass(frozen=True)
class Problem:
    marks: tuple
    question: tuple
    line: tuple

    @property
    def within(self):
        return bool(self.marks) and len(self.line) + MAX_MARKS <= CONTEXT

    @property
    def unknown(self):
        return self.marks.count(BARRIER)


class Form:
    def __init__(self, tape, mode):
        if mode not in REQUEST:
            raise ValueError("Choose number or work")
        self.tape = tape
        self.mode = mode
        self.end = tape.abc.suffix
        br = (self.end[1],)

        def ordinary(s):
            chars = tape.material(s)
            if BARRIER in chars:
                raise ValueError("The instruction cannot be drawn")
            return tape.compress(chars)

        self.prefix = (
            (tape.lookup[IM],) + ordinary("user") + br + ordinary(REQUEST[mode]) + br
        )

    def plan(self, observed):
        marks = tuple(observed)
        if not marks:
            raise ValueError("No visible question")
        part = self.tape.compress(marks)
        return Problem(marks, part, self.prefix + part + self.end)

    def open(self, packet):
        return self.plan(self.tape.observed(packet))


class Writer:
    """All legal runs compete with the voluntary stop, including non-digits."""

    def __init__(self, tape, body):
        from equisymbol.phrase_ink.write import Branches

        self.tape = tape
        self.body = body
        self.branches = Branches(tape.abc.paths)

    def write(self, batch):
        from equisymbol.phrase_ink.write import write

        if not batch or not all(p.within for p in batch):
            raise ValueError("Questions must fit the writing context")
        return write(
            self.body,
            self.tape.abc,
            self.branches,
            self.tape.ink,
            [p.line for p in batch],
            "run",
        )
