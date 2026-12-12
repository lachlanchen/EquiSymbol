"""Route dense vertical type using geometry, axis contrast and the frozen cell recognizer."""

from dataclasses import dataclass
import unicodedata
import regex

from .stream_column_gate import inspect
from .stream_read_direction import ratio
from .stream_print_columns import read_boxes, deink


def sample_indices(n, k=48):
    if n < k or k < 1:
        raise ValueError("Too few positions")
    return [((2 * j + 1) * n) // (2 * k) for j in range(k)]


def han(char):
    if not char:
        return False
    return bool(regex.fullmatch(r"\p{Unified_Ideograph}", unicodedata.normalize("NFKC", char)))


@dataclass(frozen=True)
class Survey:
    size: int
    regularity: float
    direction: float | None
    ideographs: int | None

    def accept(self, min_fraction):
        return self.ideographs is not None and self.ideographs >= 48 * min_fraction


class Route:
    def __init__(self, columns, *, level, direction):
        if not 0 < level < 1 or not 0 < direction < 3:
            raise ValueError("Invalid filter")
        self.model = columns
        self.level = level
        self.direction = direction

    def survey(self, image):
        layout, marks = inspect(self.model, image)
        angle = ratio(image) if layout.permits(self.level) else None
        count = None
        if angle is not None and angle <= self.direction:
            sample = [marks[i] for i in sample_indices(len(marks))]
            reader = self.model.reader
            hits = list(read_boxes(reader.line, deink(image), sample, self.model.policy.views))
            if len(hits) != 48:
                raise ValueError("Missing optical decision")
            count = sum(han(reader.alphabet[i]) for i, *_ in hits if 0 <= i < len(reader.alphabet))
        return Survey(len(marks), layout.strength, angle, count), marks
