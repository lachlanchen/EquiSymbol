"""Free visual writing with explicit, independently checked lifts and new marks."""

from functools import cached_property
from .language import Reply, Lens
from ..stream_written_page import Page, pen, read_bytes
from ..stream_folio import Glyph
from ..stream_whole_ink_desk import Writer, Window, Unique

FIT = "6d9366bb2e6d2d96b0d57751234a0398fa95e467dd53f4aa7ed867f4caa1f3fa"


def addresses(page, nq):
    """Replace absolute layout indices by field and glyph position, ignoring structural markers."""
    order = {}
    for j, x in enumerate(page.positions):
        if isinstance(x, Glyph):
            n = len(order)
            order[j] = dict(field="question" if n < nq else "source", position=n if n < nq else n - nq)
    return order


class WholeInk:
    """Optional writer. Restores separate weights on first use. Accepts no question strings."""

    def __init__(self, *, device="cpu", fit=FIT):
        self.writer = Writer.load("whole", fit, device=device)
        self.camera = Window()

    @cached_property
    def stamps(self):
        return Unique.load(self.writer.spec["atlas"]).pairs

    def write(self, question, source=None, *, maximum=128, project=True, cache=True):
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 2048:
            raise ValueError("Choose a limit of 1 to 2048 visual actions")
        page = Page.query(question, passage=source)
        answer = self.writer.write(
            page, maximum=maximum, sensor=self.camera, width=4096, cache=cache, full=False
        )
        visual = answer.cells.strip_labels()
        labels = []
        links = []
        index = addresses(page, len(question))
        for step, event in enumerate(answer.decisions.events):
            if event.verb == pen.DRAW:
                tile = read_bytes(visual.cells[len(labels)])
                if tile != event.ink:
                    raise ArithmeticError("Generated ink changed")
                labels.append(self.stamps[tile] if project else None)
                links.append(dict(action="draw", step=step))
            elif event.verb == pen.LIFT:
                for i in range(event.begin, event.end + 1):
                    if page.positions[i] != visual.cells[len(labels)]:
                        raise ArithmeticError("Lifted ink changed")
                    labels.append(None)
                    links.append(dict(action="lift", step=step, **index[i]))
            elif event.size:
                raise ArithmeticError("Unrecognized visible action")
        return Reply(
            visual,
            Lens(tuple(labels)),
            answer.stop,
            tuple(links),
            trace=dict(events=answer.trace(), lookup=answer.lookup),
        )
