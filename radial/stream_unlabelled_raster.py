"""Input and output in pixels for the glyph-only reader."""

from __future__ import annotations
from base64 import b64encode
from time import perf_counter

import torch
from .stream_folio import Folio
from .stream_unlabelled_reader import Reader
from .stream_edges import Edges


def from_images(files):
    if not 1 <= len(files) <= 256:
        raise ValueError("Expected 1–256 framed PNGs in reading order")
    return Folio.join(files)


@torch.inference_mode()
def ink(reader: Reader, question, article):
    """The raw image path does not load an alphabet, even for a known page."""
    t = perf_counter()
    q, doc = from_images(question), from_images(article)
    read = perf_counter()
    answer = reader.select(q, doc, raw=True)
    t1 = perf_counter()
    pages = list(answer.visual.pages())
    recovered = from_images(pages)
    edge, errors = Edges.receive(answer.edges)
    if (
        any(errors)
        or recovered.cells != answer.visual.cells
        or recovered.cells != edge.subset(doc).cells
    ):
        raise ValueError("The address must recover the complete answer from the original source")
    meta = dict(
        left=answer.left,
        right=answer.left + len(recovered),
        width=len(recovered),
        question=q.fingerprint,
        article=doc.fingerprint,
        cells=len(q) + len(doc),
        sha256=recovered.fingerprint,
        coordinate=b64encode(answer.edges).decode("ascii"),
        stop="edge",
        probability=answer.probability,
        runner_up=answer.runner_up,
        seconds=dict(decode=read - t, select=t1 - read, export_check=perf_counter() - t1),
    )
    return recovered, pages, meta
