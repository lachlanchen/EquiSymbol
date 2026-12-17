"""One visual subject, an optional book and a writer with original output ink.

No question classification or word-to-answer table. The collection sees
only a selected strip. An unsupported title gives no page and no response.
"""

from __future__ import annotations
from hashlib import sha256
from types import SimpleNamespace

from torch import nn
from safetensors.torch import load

from radial.ilm.library import Entry, Library
from radial.stream_dialogue_binding import display
from radial.stream_folio import Folio
from radial.stream_unlabelled_reader import camera
from radial.stream_selection_base import lexicon

from .strip_writer import checked, Writer, Response, paper, prompt
from .visual_subjects import Subject


def subject(eye, mapping, weights):
    if (
        eye.training
        or mapping.training
        or next(mapping.parameters()).device != next(eye.parameters()).device
    ):
        raise ValueError("Use one frozen visual field for title and ink")
    ctx = SimpleNamespace(
        eye=eye,
        layer=SimpleNamespace(encoder=SimpleNamespace(optical=mapping)),
        device=next(eye.parameters()).device,
    )
    return Subject.load(ctx, *weights)


def projection(path, pin, device="cpu"):
    bank = load(checked(path, pin))
    prefix = "encoder.optical."
    state = {k[len(prefix) :]: v for k, v in bank.items() if k.startswith(prefix)}
    net = nn.Sequential(
        nn.LayerNorm(384), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 128), nn.LayerNorm(128)
    )
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device)


class Shelf:
    """Map only reversible title ink to one existing bibliographic heading."""

    def __init__(self, joint, catalogue):
        self.joint = joint
        self.catalogue = catalogue

    def __call__(self, visible_title):
        labels = [self.joint.known(c) for c in visible_title.cells]
        if None in labels:
            return None
        record = self.catalogue.lookup("".join(labels), "entry")
        if record is None:
            return None
        visual = display(self.joint, self.catalogue, record).surface.strip_labels()
        return Entry(visual, sha256(record.text().encode()).hexdigest())


class Volumes:
    """Explicit paths for reading a supplied record and looking up one title."""

    def __init__(self, writer, selector, joint):
        if writer.eye is not selector.reader.eye:
            raise ValueError("The two operations must reuse one camera")
        self.writer = writer
        self.selector = selector
        self.joint = joint
        self.gap = paper(joint, "\n\n")

    @classmethod
    def load(cls, *, weights, literals, titles, mapping, device="cpu", root=None):
        settings = {} if root is None else dict(root=root)
        eye = camera(**settings, device=device)
        joint = lexicon(**settings)[1]
        adapter = projection(*mapping, device=device)
        return cls(
            Writer.load(weights=weights, literals=literals, eye=eye, device=device),
            subject(eye, adapter, titles),
            joint,
        )

    @classmethod
    def attach(cls, document, *, weights, literals, titles, joint=None):
        base = document if hasattr(document, "projector") else document.lines
        core = Writer.attach(base, weights=weights, literals=literals)
        return cls(core, subject(core.eye, base.projector, titles), joint or lexicon()[1])

    def counts(self, shared=None):
        def size(net):
            if net.training or any(x.requires_grad for x in net.parameters()):
                raise ValueError("Expected frozen layers")
            return sum(p.numel() for p in net.parameters())

        a = self.writer
        projector = self.selector.reader.layer.encoder.optical
        roles = dict(
            writer=size(a.net),
            subject=size(self.selector.head),
            camera=size(a.eye),
            mapping=size(projector),
        )
        extra = roles["writer"] + roles["subject"]
        standalone = sum(roles.values())
        values = dict(
            roles=roles,
            standalone=standalone,
            literal_pixels=sum(x.width * x.height for x in a.literals),
        )
        if shared is not None:
            base = shared if hasattr(shared, "projector") else shared.lines
            if base.projector is not projector or base.language.writer.writer.camera is not a.eye:
                raise ValueError("Do not infer sharing from parameter counts")
            earlier = shared.inventory()["parameters"]
            values.update(added=extra, reader=earlier, total=earlier + extra)
        return values

    def writing(self, page, q):
        return self.writer.write(prompt(self.joint, page, q))

    def visit(self, question, collection):
        # The model argument is only used for non-Folio inputs by Library.
        reader = Library(self.selector, collection, model=self.selector.reader)
        return reader.visit(paper(self.joint, question))

    def look_up(self, q, collection):
        visit = self.visit(q, collection)
        if visit.entry is None:
            return visit, Response(Folio(()), "no_page", ())
        return visit, self.writer.write(visit.prompt(self.gap))
