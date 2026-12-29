"""Show marks that could have contributed to the writing.

A correspondence measures agreement of positions and optical evidence.
Without a calibrated semantic check, neither a full path nor a high posterior
can show that the reader understood the source.
"""

from io import BytesIO
from time import monotonic
from typing import NamedTuple

from PIL import Image

from . import pages, session


class Capture(NamedTuple):
    writer_rgb: str
    frame: pages.Page


def rendered(raw, key):
    with Image.open(BytesIO(raw), formats=["PNG"]) as pic:
        if pages.identity(pic) != key:
            raise ArithmeticError("Page changed between visual readers")
        return pages.photo(pic)


def attach(model, out, previous=None):
    """Run the native reader over the same pixels, after a reply is complete.

    Retain one checked page through the current branch. Earlier answer marks
    affect the writer alone. No recovered text is used by this calculation.
    """
    record = out.record
    if not record.get("page"):
        return None
    tick = monotonic()
    key = record["page"]["rgb"]
    copied = previous
    if record["follow"]:
        if copied is None:
            record["links"] = dict(status="page_limit")
            return None
        if copied.writer_rgb != key or copied.frame.stamp != model.stamp:
            raise ArithmeticError("Different source on the retained branch")
        copied.frame.validate()
    elif previous is not None:
        raise ArithmeticError("Fresh question inherited a page")
    try:
        if copied is None:
            picture = rendered(out.files["page.png"], key)
            first = model.page(picture)
            if first.stamp != model.stamp or first.key != pages.identity(picture):
                raise ArithmeticError("Unrelated source")
            copied = Capture(key, first)
        current = copied.frame
        q = rendered(out.files["question.png"], record["question"]["rgb"])
        reading = model.ask(q, page=current)
    except ValueError:
        # The compact network has a smaller physical input limit than the writer.
        record["links"] = dict(status="unsupported", seconds=monotonic() - tick)
        return copied
    if reading.source is not current or reading.question.key != pages.identity(q):
        raise ArithmeticError("Changed observation in native alignment")
    session.trace_reply(model, reading, record, out.files)
    for k, v in record["trace"]["files"].items():
        if k in record["sha256"] or pages.sha(out.files[k]) != v:
            raise ArithmeticError("Conflicting correspondence")
        record["sha256"][k] = v
    record["links"] = dict(
        status="available",
        seconds=monotonic() - tick,
        question=reading.question.key,
        page=current.key,
        clipped=current.view.before_limit > len(current.view.marks),
        native=model.stamp,
    )
    return copied
