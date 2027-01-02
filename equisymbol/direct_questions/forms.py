"""A one-turn question carried entirely by visible paired marks."""

from equisymbol.answer_runs.tape import BARRIER
from equisymbol.phrase_ink.alphabet import IM
from equisymbol.written_numbers.forms import Problem, Writer, VIEWS, tidy

__all__ = ["Form", "Problem", "Writer", "INSTRUCTION", "MODES", "VIEWS", "tidy"]
INSTRUCTION = "Answer the question in its language. Give only the shortest complete answer, without explanation."
MODES = ("ask",)


class Form:
    def __init__(self, tape, mode="ask"):
        if mode not in MODES:
            raise ValueError("Unknown question mode")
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
            (tape.lookup[IM],) + ordinary("user") + br + ordinary(INSTRUCTION) + br
        )

    def plan(self, observed):
        marks = tuple(observed)
        if not marks:
            raise ValueError("No visible question")
        part = self.tape.compress(marks)
        return Problem(marks, part, self.prefix + part + self.end)

    def open(self, packet):
        return self.plan(self.tape.observed(packet))
