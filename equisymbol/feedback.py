"""Attach an optional print feedback writer to any stream front end."""

from radial.ilm.focus import PageWriter


def feedback(folder=None, *, device="cpu", mode="address", **options):
    """An ILM with the measured 54.75 M visual writer and a chosen feedback rule.

    Supply the directory created by research.export_ilm_feedback. The
    larger checkpoint is optional and is not part of the small base wheel.
    """
    from radial.ilm.redraw import FeedbackPen, FOLDER

    pen = FeedbackPen(FOLDER if folder is None else folder, device=device, mode=mode)
    return PageWriter(pen=pen, device=device, **options)


def readback(reply, *, minimum=0.8, opaque="\ufffc"):
    """Text hypothesis after generation. Use reply.projection for exact readings only."""
    from radial.stream_written_page import Reading

    view = reply.trace.get("reading") if isinstance(reply.trace, dict) else None
    if not isinstance(view, Reading) or len(view.names) != len(reply.visual):
        raise ValueError("Expected an interpreted print feedback reply")
    return view.project(minimum=minimum, opaque=opaque)
