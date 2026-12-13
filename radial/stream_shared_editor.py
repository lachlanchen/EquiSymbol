"""A sparse illustrated writer with one native language model and one optical reader."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import torch

from .stream_dispatch import ARMS, Gate, Choice, ROOT
from .stream_excerpt_reader import attach as field_attach, CHOSEN
from .stream_illustrated_writer import Illustrator, Response
from .stream_placement_reader import attach as illustrated_attach

FIELD = "4facc6f7e80de402cffd1eff48a12e5726eb371875e3761b8b00034d7d8cf38a"
ILLUSTRATED = "fae6c8bdaec5ee0ba930f2b9aa78759388f0efc0aa011c73ab70116640856c70"


@dataclass(frozen=True)
class Selected(Response):
    choice: Choice

    def trace(self, full=False):
        return dict(**super().trace(full), dispatch=self.choice.report())


class SharedEditor:
    arm = "shared"

    def __init__(self, gate, members):
        if tuple(members) != ARMS:
            raise ValueError("Expected the three trained editors")
        base = members["picture"]
        self.agent = base.agent
        self.joint = base.joint
        self.table = base.table
        self.network = base.network
        self.reader = base.reader
        self.gate = gate
        self.members = members
        if any(
            (
                e.agent is not self.agent
                or e.joint is not self.joint
                or e.table is not self.table
                or e.network is not self.network
                or e.reader is not self.reader
                or e.module.learned != 1357698
            )
            for e in members.values()
        ):
            raise ValueError("Editors must share one sensor, one spelling and one language model")

    @classmethod
    @torch.inference_mode()
    def attach(cls, agent, card, fit, *, picture=None, field=None, root=ROOT):
        """Restore the three releases. Share the original state when already resident."""
        gate = Gate.load(fit, root)
        root = Path(root)
        with agent.guard:
            base = picture if picture is not None else Illustrator.attach(agent, card, CHOSEN, root=root)
            if base.arm != "pointer" or base.agent is not agent:
                raise ValueError("Exact picture editor required")

            def share(other, wanted):
                if (
                    other.arm != wanted
                    or other.agent is not agent
                    or other.network is not base.network
                    or not torch.equal(other.table, base.table)
                ):
                    raise ValueError("Mixed editor releases")
                # All three loaders check the lineage of the very same descriptor bank.
                # A shallow view keeps the caller's existing engine unchanged.
                import copy

                result = copy.copy(other)
                result.reader = base.reader
                result.table = base.table
                return result

            second = share(
                field if field is not None else field_attach(agent, card, FIELD, root=root), "excerpts"
            )
            third = share(illustrated_attach(agent, card, "early", ILLUSTRATED, root=root), "early")
            return cls(gate, dict(picture=base, field=second, illustrated=third))

    def sizes(self):
        n = sum(p.numel() for p in self.network.parameters())
        reader = sum(p.numel() for p in self.reader.model.parameters())
        k = int(self.gate.weights.size)
        editors = {name: engine.module.learned for name, engine in self.members.items()}
        return dict(
            language=n,
            picture_reader=reader,
            gate=k,
            editors=editors,
            resident=n + reader + k + sum(editors.values()),
            single_path=n + reader + k + max(editors.values()),
            shared_table_bytes=self.table.numel() * self.table.element_size(),
        )

    def choose(self, source):
        choice = self.gate.score(source)
        return choice, self.members[choice.arm]

    @torch.inference_mode()
    def answer(self, q, *, edit=None, notify=None):
        with self.agent.guard:
            choice, writer = self.choose(q.query.folio)
            reply = writer.answer(q, edit=edit, notify=notify)
            return Selected(self.arm, reply.visit, reply.answer, reply.items, reply.edited, choice)
