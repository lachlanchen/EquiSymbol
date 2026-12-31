"""Deliver an English review quotation only when the trained reader accepts it."""

from .desk import check
from . import workbook as w


class Review:
    def __init__(self, index, pin):
        from ..review_reader import Reader

        self.engine = Reader.load(pin, root=index)

    def respond(self, paper, q, out, cancel):
        ask, cap = w.observe_question(self.engine.model, q)
        item = self.engine.inspect(paper, ask)
        check(cancel)
        view = item.step.observation
        changed = out.capture(view, item.step.question)
        if cap is not None:
            out.add("capture", cap.stream(0, len(cap)), field=cap)
        take = item.odds > self.engine.threshold
        where = []
        mass = None
        if take:
            answer = item.choose(self.engine.mode)
            where.append(
                out.span(view, answer.left, answer.right, "quote", source=answer.source)
            )
            response = out.add("answer", answer.visible)
            if response["packet"] != w.digest(answer.packets()[1].payload):
                raise ArithmeticError("Different review after display")
            if answer.source != answer.visible:
                out.add("original", answer.source)
            mass = float(answer.probability)
        return dict(
            action="quote" if take else "declined",
            used_previous=False,
            changed=changed,
            windows=len(view.windows),
            locations=where,
            mass=mass,
            gate=dict(
                score=item.odds, threshold=self.engine.threshold, language=item.language
            ),
        )
