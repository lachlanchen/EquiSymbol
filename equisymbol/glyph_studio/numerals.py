"""Use the arithmetic course's physical spelling table on keyboard requests."""

from equisymbol.letter_parts import alphabet, marks
from equisymbol.studio_ink import desk, typeset
from . import illustrated


def opening(value):
    text = typeset.typed(value)
    if text is None:
        return value, None
    return marks.palette().typed(text).eqr, text


def dispatch(
    submit,
    value,
    operation,
    question=None,
    *,
    layout="rows",
    temporary=False,
    progress=None,
):
    page, text = opening(value) if operation in ("number", "work") else (value, None)
    out = submit(
        page, operation, question, layout=layout, temporary=temporary, progress=progress
    )
    if text is not None:
        if out.source.eqr != page:
            raise ValueError("Problem changed before calculation")
        out.report["field_types"][0] = desk.kind(value)
        desc = typeset.describe(text, out.source, False)
        desc.update(renderer="arithmetic", nfc_spaces=alphabet.tidy(text) != text)
        out.report["typing"]["page"] = desc
    return out


class Studio(illustrated.Studio):
    def submit(
        self,
        value,
        operation,
        question=None,
        *,
        layout="rows",
        temporary=False,
        progress=None,
    ):
        return dispatch(
            super().submit,
            value,
            operation,
            question,
            layout=layout,
            temporary=temporary,
            progress=progress,
        )
