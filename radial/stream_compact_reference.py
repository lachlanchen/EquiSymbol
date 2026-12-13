"""Use the compact vocabulary and the original reference adapter in one CPU reader."""

from __future__ import annotations
from pathlib import Path
from .stream_compact_words import Vocabulary, VISUAL, manifest, require, restore
from .stream_illustrated_writer import (
    Illustrator,
    STUDY,
    ARMS,
    OPTICS,
    ADAPTER,
    Edition,
    Adapter,
    Reader,
    HERE,
)


class CompactIllustrator(Illustrator):
    def __init__(self, agent, module, reader, arm):
        # Never invoke the float constructor. Its explicit cache retains the dense vocabulary.
        if agent.model.shelf is None:
            raise ValueError("Install the indexed library")
        self.agent = agent
        self.joint = agent.joint
        self.network = agent.model.language
        self.table = Vocabulary(agent.model._session)
        self.device = self.table.device
        self.module = module.eval().requires_grad_(False)
        self.reader = reader
        self.arm = arm

    @classmethod
    def attach(cls, agent, card, expected, *, root=HERE):
        root = Path(root).resolve()
        with agent.guard:
            net = require(agent, card, root)
            choice = manifest(root, STUDY + "/choice.json", expected)
            label = choice["choice"]
            if label not in ARMS:
                raise ValueError("Invalid reference arm")
            h = manifest(root, STUDY + "/" + label + ".json", choice["arms"][label])
            if (
                h["parent"]["weights"] != card["parent_language"]
                or h["arm"] != label
                or h["arts"] != VISUAL
                or h["loss"] != choice["loss"][label]
                or h["data"] != choice["data"]
                or h["weights"] != choice["selected"]
            ):
                raise ValueError("Mixed release or changed parent")
            visual = manifest(root, ADAPTER, VISUAL)
            if visual["base"]["weights"] != card["parent_language"] or visual["arm"] != "visual":
                raise ValueError("Wrong picture update")
            reader = Reader.load(root / OPTICS, expected=visual["descriptors"]["manifest"], device="cpu")
            module = Edition(net.cfg, Adapter(net.cfg, visual["drawing_dim"]), copy=label == "pointer")
            if module.learned != h["n"] or reader.views * reader.model.output != visual["drawing_dim"]:
                raise ValueError("Invalid adapter size")
            return cls(agent, restore(module, root, h), reader, label)
