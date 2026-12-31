"""Expose the calibrated bilingual reader without supplying an expected task."""

from .desk import check
from . import workbook as w


class Unified:
    def __init__(self, index, pin):
        from ..responsive_page import Reader

        self.engine = Reader.load(index, pin=pin)

    def respond(self, paper, q, out, cancel):
        from ..number_places import decimal

        result, view, cap = self.engine.read(paper, q)
        check(cancel)
        changed = out.capture(view, len(view.question))
        if cap is not None:
            out.add("capture", cap.stream(0, len(cap)), field=cap)
        gate = result.decision
        answer = result.answer
        if gate.script not in (0, 1) or (answer is None) != gate.declined:
            raise ArithmeticError("Inconsistent reply")
        where = []
        if answer is not None:
            saved = out.add("answer", answer.ink)
            if saved["packet"] != w.digest(answer.packet().payload):
                raise ArithmeticError("Reply marks changed")
            for j, item in enumerate(answer.operands):
                quote = item.units is None
                where.append(
                    out.span(
                        view,
                        item.start,
                        item.stop,
                        "quote" if quote else "operand",
                        source=item.source,
                        operand=None if quote else decimal(item.units),
                    )
                )
                if item.source != item.proposed:
                    out.add("original" if quote else f"operand{j+1}", item.source)
        return dict(
            action="declined" if answer is None else answer.operation,
            changed=changed,
            used_previous=False,
            windows=len(view.windows),
            locations=where,
            mass=None if answer is None else float(gate.probability),
            gate=dict(
                score=float(gate.log_odds),
                threshold=gate.cutoff,
                language=("en", "zh")[gate.script],
            ),
        )
