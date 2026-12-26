"""Frozen reader selection with branch-local continuation and no mixed histories."""

from __future__ import annotations
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from . import gain_release, read_gain, sightline_model
from .visual_dialogue import reading_notebook, reading_rotation

ROTATIONS = {
    "plane": "bb9a772a7a93537b6750e03d3e166dc253c9f9adfe26630877e47f40c60fb6c9",
    "tile": "b09e1a6f98b0fa4b97755530456c1869cc554e98be36925abf04fb68354d512b",
}
WRITERS = ("original", "ink", "gain", *ROTATIONS)


@contextmanager
def adapted(reader, arm):
    if arm == "gain":
        with read_gain.adapted(
            reader, gain_release.SHA256, gain_release.ORIGIN
        ) as model:
            yield model
    elif arm in ROTATIONS:
        if reader.about.get("adapter_sha256") is not None or reader.about.get(
            "arm"
        ) not in ("original", None):
            raise ValueError("The rotation requires the original weights")
        pin = ROTATIONS[arm]
        rotation = reading_rotation.read(arm, digest=pin)
        count = dict(
            reader.about["components"], location=0, adaptation=reading_rotation.COUNT
        )
        info = dict(
            reader.about,
            arm=arm,
            adapter_sha256=pin,
            gain_origin_sha256=gain_release.ORIGIN,
            spatial=None,
            components=count,
            parameters=sum(count.values()),
            backbone=reader.about["source"],
            source=reader.about["source"] + " + " + arm + " (research)",
        )
        with reading_rotation.install(
            reader.net.model, rotation, origin=gain_release.ORIGIN
        ):
            model = sightline_model.Reader(
                reader.net, reader.proc, info, eye=reader.camera.eye
            )
            model.lock = reader.lock
            yield model
    elif arm in ("original", "ink"):
        yield reader
    else:
        raise ValueError("Unknown reading weights")


def _versions(net):
    # Keep parameter identities and mutation counters, never an extra tensor.
    return tuple(
        (id(p), p.data_ptr(), None if p.is_inference() else p._version)
        for p in net.parameters()
    )


def _external(net):
    return tuple(
        (id(m), tuple(m._forward_pre_hooks), tuple(m._forward_hooks))
        for m in net.modules()
        if m._forward_hooks or m._forward_pre_hooks
    )


def identity(app, arm):
    base = app._gate.base
    if arm not in WRITERS:
        raise ValueError("Unknown writer")
    if arm == "ink":
        update = app._ink.about["adapter_sha256"], _versions(app._gate.delta)
    elif arm == "gain":
        update = gain_release.SHA256
    else:
        update = ROTATIONS.get(arm)
    return (
        arm,
        id(app),
        id(base.net),
        id(base.proc),
        update,
        _versions(base.net),
        _external(base.net),
    )


@dataclass(frozen=True)
class History:
    """A single complete history. The attention storage stays in the notebook."""

    key: tuple
    state: reading_notebook.State

    @property
    def arm(self):
        return self.key[0]


@contextmanager
def writer(app, arm):
    if arm not in WRITERS:
        raise ValueError("Unknown writer")
    with app._gate.turn(ink=arm == "ink"):
        with adapted(app._ink if arm == "ink" else app._gate.base, arm) as model:
            yield model


def reply(app, arm, history, question, *, page=None, follow=False, **options):
    """Read one turn. Reattach verified coefficients before accessing KV memory.

    A new notebook takes a fresh hook stamp inside the exclusive interval.
    Only the immutable attention state of the same reader may cross intervals.
    The caller owns the old branch until the new answer has also been exported.
    """
    if arm == "original" or arm not in WRITERS:
        raise ValueError("Expected a fitted writer")
    if follow and (history is None or page is not None or history.arm != arm):
        raise ValueError("Resume the same writer without a new page")
    with app._gate.turn():
        key = identity(app, arm)
        if follow and key != history.key:
            raise ValueError("The reading weights changed. Start a new conversation.")
        base = app._ink if arm == "ink" else app._gate.base
        extra = (
            app._gate.delta.apply_to(base.net.model) if arm == "ink" else nullcontext()
        )
        with extra, adapted(base, arm) as model:
            book = reading_notebook.Notebook(model)
            if follow:
                book._state = history.state
            response = book.ask(
                question, page=page, mode="whole", follow=follow, **options
            )
            current = History(key, book._state) if book.history is not None else None
        if identity(app, arm) != key:
            raise RuntimeError("Reading weights changed during the turn")
        return response, current
