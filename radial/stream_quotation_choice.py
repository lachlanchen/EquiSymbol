"""Explicit reader comparison. Both choices see the same ink and local edition."""

import hashlib
from copy import copy
from dataclasses import replace


def share(desk, reader, digest, *, name="excerpts", typed=False):
    """A read-only view with a separate prefix domain and optical decoder cache."""
    if reader.agent is not desk.agent or "reference" not in desk.writers:
        raise ValueError("Use one language backbone")
    alternate = copy(desk)
    alternate.writers = dict(desk.writers, reference=reader)
    alternate.optical_decoders = dict.fromkeys(desk.optical_decoders)
    alternate.signature = hashlib.sha256(f"{desk.signature}/{name}/{digest}".encode("ascii")).hexdigest()
    alternate.choices = {}
    if typed:
        alternate.signs = None
        alternate.optical_decoders = {}
    elif desk.signs is not None and "reference" in desk.signs.readers:
        from .stream_drawing_dialogue import Library

        alternate.signs = replace(
            desk.signs,
            readers=dict(desk.signs.readers, reference=Library(desk.signs.book, reader)),
        )
    return alternate


def install(desk, fit):
    from .stream_desk_precision import Checked
    from .stream_excerpt_reader import attach

    author = attach(desk.agent, desk.card, fit)
    # attach verifies the encoder binding. Reuse the live weights and image bank.
    base = desk.writers["reference"]
    author.reader = base.reader
    author.table = base.table
    author.module = Checked(author.module)
    desk.choices["excerpts"] = share(desk, author, fit)


def serve(desk, request, send):
    name = request.get("author")
    if (
        request.get("op") != "generate"
        or request.get("route") != "reference"
        or not isinstance(name, str)
        or name not in desk.choices
    ):
        raise ValueError("Unavailable illustrated reader")
    if name in ("subject", "guided") and request.get("visible") is not None:
        raise ValueError("Use the standard decoding policy for this illustrated editor")
    view = desk.choices[name]
    item = request.copy()
    del item["author"]

    def emit(packet):
        if packet.get("event") == "result":
            packet = dict(packet, author=name, author_model=view.signature)
        send(packet)

    return view.handle(item, emit)
