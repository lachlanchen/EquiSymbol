"""Keep exact class masses and question coordinates on a reading-only CPU path."""

from copy import copy
from . import alphabet_attention


def scores_only(
    x, keys, values, scale, slots, gaps, query, keep, threshold, block=1024
):
    # The source argmax, partition, gap override, display and per-query probabilities
    # have no value-matrix dependency. Use the same score and reduction kernels.
    return alphabet_attention.sequential(
        x, keys, values[:, :0], scale, slots, gaps, query, keep, threshold, block
    )


def project(engine):
    """Make a private view of a Root reader, never edit the shared optical reader."""
    from .paper_reader import Reader

    cam = engine.camera
    if (
        cam.mode != "words"
        or cam.system.device.type != "cpu"
        or cam.system.contraction is not alphabet_attention.sequential
    ):
        raise ValueError("Only an original CPU quote reader supports this projection")
    view = copy(cam)
    view.system = copy(cam.system)
    view.system.contraction = scores_only
    return Reader(view, engine.model)
