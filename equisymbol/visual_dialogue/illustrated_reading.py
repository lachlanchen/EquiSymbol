"""End-to-end visual selection with three explicit costs for reading a question.

A local reader has no language model. The deferred reader and the general
reader share the same visual subject proposal, direction and spelling policy.
"""

from __future__ import annotations
from contextlib import contextmanager
from hashlib import sha256
import json
from time import perf_counter

import torch

from . import (
    atlas_book,
    chronology,
    order_paths,
    printed_question,
    shared_reader,
    subject_patches,
    visible_subject as v,
    visual_order,
    volume,
)

NETWORKS = "5417a70a600b08fa8ce097f3ea3a282aef63af6972db9089d131932229536d06"
FILES = volume.BASE / "evidence/stream-v1"
STUDY = FILES / "visible-subject"
POINTER = order_paths.ROOT / "point.safetensors"
CACHE = volume.BASE / ".local/stream-v1/visible-subject/printed.npz"
TASKS = ("joint", "deferred", "local")


def metadata(path, pin):
    raw = path.read_bytes()
    if not pin or sha256(raw).hexdigest() != pin:
        raise ValueError("Changed model record")
    return json.loads(raw)


def optics(fit_pin, *, small=False):
    fit = metadata(STUDY / "fit.json", fit_pin)
    atlas = metadata(STUDY / "alphabet.json", fit["alphabet"])
    patches = subject_patches.restore(CACHE, atlas["digest"])
    pointer = v.locator(POINTER, fit["weights"], patches)
    data = metadata(FILES / "local-illustrations/networks.json", NETWORKS)["networks"]

    def restored(name, factory):
        return order_paths.load_model(
            factory, order_paths.ROOT / (name + ".safetensors"), data[name]["sha256"]
        )

    return (
        pointer,
        restored("caption", visual_order.Caption),
        restored("direction", order_paths.Direction) if small else None,
    )


def count(net):
    return sum(p.numel() for p in net.parameters()) if net is not None else 0


class OpticalInput(shared_reader.Reader):
    def __init__(self):
        eye = printed_question.Eye()
        camera = count(eye.model)
        super().__init__(
            None,
            None,
            dict(
                source="optical",
                model="pictured history",
                parameters=camera,
                components={"camera": camera},
                device="cpu",
            ),
            eye=eye,
        )

    def compose(self, *parts):
        if len(parts) > 1:
            # No image processor or Qwen patches on this path. Keep small
            # mixed glyphs in the same line. A whole photograph stands alone.
            if any(isinstance(p, bytes) for p in parts):
                raise ValueError(
                    "Supply a single photograph, or combine typed and glyph fragments"
                )
        return super().compose(*parts)


def vote(proposal, point, order, clock):
    return v.Reading({"joint": proposal}, {}, {"joint": point}, None, order, clock)


def unavailable():
    return dict(reverse=None, state="unneeded")


def selected(book, proposal):
    letters = v.title_stream(proposal.name)
    table, status = v.entry(book, letters)
    if proposal.name is None:
        status = proposal.reason
    return letters, table, status


class Reader:
    """One stream to a subject patch, one lookup, then the requested drawing sequence."""

    def __init__(
        self,
        reader,
        pointer,
        caption,
        book,
        edition,
        policy,
        *,
        direction=None,
        eye=None,
    ):
        if policy not in TASKS or (policy == "local") != (direction is not None):
            raise ValueError("Incompatible reading components")
        if (policy == "local") != (reader.net is None):
            raise ValueError("Do not keep a language model in the optical reader")
        if policy == "local" and eye is not None:
            raise ValueError("Unexpected spelling search")
        self.reader = reader
        self.policy = policy
        self.book = book
        self.edition = edition
        self.pointer = pointer
        self.caption = caption
        self.direction = direction
        self.eye = eye
        if reader.net is not None:
            if reader.about.get("arm", "original") != "original":
                raise ValueError("Use the unchanged general model")
            if self.eye is None:
                self.eye = v.Eye(reader, pointer)
            if self.eye.reader is not reader or self.eye.points["joint"] is not pointer:
                raise ValueError("Both paths must use the same models")
        components = dict(
            reader.about["components"],
            subject=count(pointer.network),
            caption=count(caption),
            order=count(direction),
        )
        self.about = dict(
            reader.about,
            components=components,
            parameters=sum(components.values()),
            illustrated_path=policy,
        )

    def select(self, image):
        if self.policy == "joint":
            r = self.eye.inspect(image)
            return r, selected(self.book, r.decisions["joint"]), True
        start = perf_counter()
        p = self.pointer.read(image)
        proposed = v.from_point(p)
        decision = None
        if proposed.name is not None or self.policy == "local":
            decision = selected(self.book, proposed)
            if decision[1] is None or self.policy == "local":
                order = (
                    unavailable() if decision[1] is None else self.direction.read(image)
                )
                clk = dict(reader_s=perf_counter() - start)
                return vote(proposed, p, order, clk), decision, False
        # The position was already computed once. Neither the inventory nor
        # the opened table can change the next vote.
        r = self.eye._finish(image, {"joint": p}, start, None, False)
        if decision is None:
            decision = selected(self.book, r.decisions["joint"])
        elif r.decisions["joint"] != proposed:
            raise ArithmeticError("Accepted proposal changed")
        return r, decision, True

    @torch.inference_mode()
    def ask(self, *question):
        with self.reader.lock:
            start = perf_counter()
            q = self.reader.compose(*question)
            image = q.picture()
            r, (letters, table, status), used = self.select(image)
            proposal = r.decisions["joint"]
            seq = None
            if table is not None:
                if not isinstance(r.order["reverse"], bool):
                    raise ValueError("Order is missing")
                surface = chronology.observe(self.caption, table)
                seq = chronology.write(table, surface, r.order["reverse"])
            elapsed = perf_counter() - start
            meta = dict(self.about, called_general=used)
            result = v.m.Readout(
                proposal, letters, r.order, r.clocks | dict(complete_s=elapsed)
            )
            return v.Answer(meta, q, result, status, table, seq, r, self.edition)


@contextmanager
def opened(fit_pin, policy="deferred", edition="commons", device="0", folder=None):
    """Acquire exactly one model and exactly one illustrated edition."""
    if policy not in TASKS:
        raise ValueError("Unknown reading path")
    torch.set_num_threads(1)
    with atlas_book.open_book(edition) as book:
        point, caption, small = optics(fit_pin, small=policy == "local")
        if small is not None:
            yield Reader(
                OpticalInput(), point, caption, book, edition, policy, direction=small
            )
        else:
            from equisymbol import sightline_model as app

            with app.opened(device, folder, arm="original") as reader:
                yield Reader(reader, point, caption, book, edition, policy)
