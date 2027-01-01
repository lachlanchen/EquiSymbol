"""Project a paired visual stream to English run addresses without reading text."""

from dataclasses import dataclass

from equisymbol.paired_stream import PairedStrip
from . import addresses as a


@dataclass(frozen=True)
class Reading:
    # The full original and optical readings survive even where a cut has
    # no English interpretation.
    paired: PairedStrip
    marks: bytes
    runs: list[int]
    spans: list[tuple[int, int]]
    status: str


class Input:
    def __init__(self, description):
        self.ink = a.Surface(description["grid"])
        self.table = a.Runs(description["runs"])

    def inspect(self, packet: bytes) -> Reading:
        paired = PairedStrip.loads(packet)
        marks = self.ink.english(paired.reading)
        if not marks:
            status = "blank"
        elif len(marks) > a.MAX_SOURCE:
            status = "too_many_marks"
        else:
            runs, spans = self.table.encode(marks)
            if len(runs) <= a.MAX_RUN:
                if self.table.unpack(runs) != marks:
                    raise ValueError("A visual run changed its mark boundaries")
                return Reading(paired, marks, runs, spans, "ready")
            status = "too_many_runs"
        return Reading(paired, marks, [], [], status)
