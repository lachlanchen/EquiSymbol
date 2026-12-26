"""Optional recurrent program for the visual-value memories and their shared parent.

Open once per device, keep one handle per live conversation. Every fresh
page gets its own encoder pass. Earlier histories may be branched.
"""

from __future__ import annotations

from contextlib import contextmanager
import torch

from . import ilm_memory as memory
from .visual_dialogue import reading_notebook as n
from .visual_dialogue import shared_writing as writer


@contextmanager
def access(desk, arm):
    if arm not in writer.SUPPORTED:
        raise ValueError("This program requires unmodified continuation weights")
    if arm != "original":
        with desk.field(arm) as pair:
            yield pair
    else:
        with desk.app._gate.turn():
            key = memory.recipes.identity(desk.app, arm)
            yield desk.app._gate.base, key
            if key != memory.recipes.identity(desk.app, arm):
                raise RuntimeError("Backbone changed during a turn")


class Compiled:
    """One compiled writing desk with private, immutable history handles."""

    compiled_arms = writer.SUPPORTED

    def __init__(self, desk: memory.Writers):
        self.desk = desk
        self.app = desk.app
        self.pins = desk.pins
        with access(self.desk, "original") as (reader, _), reader.lock:
            self.work = writer.Workspace(reader.net)

    @property
    def about(self):
        w = self.work
        return dict(
            self.desk.about,
            recurrent=dict(
                writers=list(writer.SUPPORTED),
                capacity=writer.MAX,
                launches=len(w.programs),
                scratch=w.slots.numel() * w.slots.element_size(),
            ),
        )

    def ask(self, arm, question, **options):
        if arm == "line":
            return self.desk.ask(arm, question, **options)
        return self._run(self.work.compose, arm, question, **options)

    @torch.inference_mode()
    def _run(
        self,
        call,
        arm,
        question,
        *,
        page=None,
        history=None,
        follow=False,
        sight=True,
        limit=192,
        before_feedback=None,
        inspect=None,
        intervene=None,
    ):
        if not isinstance(follow, bool) or not isinstance(sight, bool):
            raise ValueError("Select the reading and follow-up mode")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Choose a maximum of 1 to 512 decisions")
        with access(self.desk, arm) as (reader, key), reader.lock:
            if follow and (
                history is None
                or page is not None
                or history.arm != arm
                or history.key != key
                or history.state.history is None
            ):
                raise ValueError(
                    "A continuation needs the same reader and a completed turn"
                )
            q = reader.compose(question)
            if page is not None:
                source = reader.inspect(page)
                root = n.build(reader, source, "whole")
                previous = root
                plan = n.request(reader, q, root, document=False, sight=sight)
                target = plan.target
            else:
                source = history.state.source if follow else None
                root = history.state.root if follow else None
                previous = history.state.history if follow else None
                plan = n.speech.compile_request(reader, q, None, "whole", sight=sight)
                target = (
                    n.speech.extend(reader.proc.tokenizer, previous, plan.target)
                    if follow
                    else plan.target
                )

            answer, past = call(
                reader.net,
                target,
                previous,
                limit,
                before_feedback,
                inspect=inspect,
                intervene=intervene,
            )
            if root is not None:
                if past is not None:
                    root = n.rebase(root, past)
                elif follow:
                    root = n.clone(root)
            state = n.State(source, "whole" if source is not None else None, root, past)
            direct = plan.route == "readback"
            observed = (
                q.lexical(reader.proc.tokenizer)
                if direct
                else n.session.View(
                    q.picture(), plan.target.planes[-1], q.page, q.glyphs
                )
            )
            result = n.session.Result(
                answer,
                observed,
                "reading-desk",
                len(target.ids),
                previous.n if follow else 0,
                follow,
                False,
            )
            about = dict(
                reader.about, notebook=state.report(), opened_page=page is not None
            )
            reply = n.sightline.Reply(
                about,
                n.reading.Turn(q, source, direct, result),
                state.mode or ("whole" if target.planes else "alphabet"),
                limit,
                tuple(map(n.field.shape, target.planes)),
            )
            handle = memory.History(arm, key, state) if past is not None else None
            return n.speech.Exchange(reply, plan.receipt()), handle
