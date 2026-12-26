"""Search the ordered, visible output of a reader without a transcription table."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

from radial.stream_folio import Folio

ORDER = 8
SATURATION = 4
SCALE = 1024
PAGE_LIMIT = 512
QUESTION_LIMIT = 96
COPY = (
    "Transcribe the text in this picture in reading order. "
    "Preserve the original writing and language. "
    "Copy only what is printed. Do not answer any question or add comments."
)


def query(tokenizer, plane):
    from . import prompt

    ids = prompt.script(tokenizer, (None, COPY), [plane.length])
    return prompt.Prompt(tuple(ids), (plane,))


def shapes(stream: Folio):
    """Opaque addresses of actual output positions, with no case or space edits."""
    if not isinstance(stream, Folio):
        raise TypeError("Pass visible glyphs")
    return tuple(bytes.fromhex(cell.digest) for cell in stream.cells)


@lru_cache(maxsize=8192)
def price(total, frequency):
    """Round 1024 log2(total/frequency) to nearest using only integers.

    The floor of twice the value is the high-bit index of the integer quotient.
    """
    if (
        not isinstance(total, int)
        or isinstance(total, bool)
        or not isinstance(frequency, int)
        or isinstance(frequency, bool)
        or not 0 < frequency <= total
    ):
        raise ValueError("Use a positive count of distinct pages")
    return (total ** (2 * SCALE) // frequency ** (2 * SCALE)).bit_length() // 2


def strength(visual):
    if not visual or any(
        isinstance(x, bool) or not isinstance(x, Integral) for x in visual
    ):
        raise ValueError("Use the unrounded integer page scores in source order")
    positions = {
        x: i + 1 for i, x in reversed(list(enumerate(sorted(visual, reverse=True))))
    }
    return tuple(SATURATION * price(len(visual), positions[x]) for x in visual)


@dataclass(frozen=True, slots=True)
class Choice:
    scores: tuple[int, ...]
    winner: int
    # Half-open question span (start, end), page start, total pages matched, value.
    spans: tuple[tuple[int, int, int, int, int], ...]
    margin: int
    stable: bool

    def record(self):
        return dict(
            scores=self.scores,
            winner=self.winner,
            spans=self.spans,
            margin=self.margin,
            stable=self.stable,
        )


class Concordance:
    """An inverted file over visual marks. A page may match at any offset."""

    def __init__(self, documents):
        posts = defaultdict(dict)
        self.documents = tuple(tuple(r) for r in documents)
        if not self.documents:
            raise ValueError("A collection must contain at least one page")
        for page, row in enumerate(self.documents):
            for i in range(len(row)):
                for k in range(1, min(ORDER, len(row) - i) + 1):
                    posts[row[i : i + k]].setdefault(page, i)
        self.posts = dict(posts)
        self.postings = sum(map(len, posts.values()))
        self.n = len(self.documents)
        self.edit_bound = SATURATION * price(self.n, 1)
        self.weight = (0,) + tuple(price(self.n, d) for d in range(1, self.n + 1))

    @classmethod
    def from_pages(cls, pages):
        return cls(shapes(p) for p in pages)

    def search(self, question: Folio, visual):
        return self.select(shapes(question), visual)

    def select(self, symbols, visual, *, width=ORDER, bonus=True):
        """Optimal nonintersecting query matches, with an optional image prior."""
        v = tuple(visual)
        if (
            len(v) != self.n
            or not isinstance(width, int)
            or isinstance(width, bool)
            or not 1 <= width <= ORDER
        ):
            raise ValueError("One score per page and a supported span length required")
        base = strength(v) if bonus else (0,) * self.n
        q = tuple(symbols)
        best = [list(base)]
        back = [{}]
        for j in range(1, len(q) + 1):
            current = best[-1].copy()
            prev = {}
            for k in range(1, min(j, width) + 1):
                pages = self.posts.get(q[j - k : j])
                if not pages:
                    continue
                w = min(k, SATURATION) * self.weight[len(pages)]
                if not w:
                    continue
                earlier = best[j - k]
                for d, pos in pages.items():
                    new = earlier[d] + w
                    if new > current[d]:
                        prev[d] = (j - k, j, pos, len(pages), w)
                        current[d] = new
            best.append(current)
            back.append(prev)
        result = tuple(best[-1])
        selected = max(range(self.n), key=lambda i: (result[i], v[i] if bonus else 0))
        j = len(q)
        path = []
        while j:
            run = back[j].get(selected)
            if run is None:
                j -= 1
            else:
                path.append(run)
                j = run[0]
        runner = max(
            (s for i, s in enumerate(result) if i != selected), default=result[selected]
        )
        margin = result[selected] - runner
        return Choice(
            result,
            selected,
            tuple(reversed(path)),
            margin,
            self.n == 1 or margin > 2 * self.edit_bound,
        )
