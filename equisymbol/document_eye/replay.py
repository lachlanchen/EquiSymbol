"""Run the existing shared writer inside the full-resolution reading room.

The earlier compiled desk rebuilds a 'whole' view on every fresh turn.
Here a repeated question may share the 2,560-position photograph, even
after earlier dialogue. No model or process-wide forward hook is changed.
"""

import torch
from equisymbol.visual_dialogue import reading_notebook as book, shared_writing
from . import conversation


class Notebook(book.Notebook):
    """Single-line vision notebook, retaining the original gate and rollback."""

    def __init__(self, reader):
        with reader.lock:
            super().__init__(reader)
            self.workspace = shared_writing.Workspace(reader.net)

    @torch.inference_mode()
    def _answer(self, parts, page, mode, follow, sight, document, limit, callback):
        if mode != "full2560" or sight is not True or document is not False:
            raise ValueError("Replay needs the full visual conversation")
        r, old = self.reader, self._state
        if self._stamp != book.open_sheet._identity(r):
            raise RuntimeError("The visual reader changed")
        if (
            not isinstance(follow, bool)
            or follow
            and (page is not None or old.history is None)
        ):
            raise ValueError("Continue only a completed answer with a new question")
        if limit is None:
            limit = 192
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Choose 1 to 512 decisions")
        q = r.compose(*parts)
        rebuilt = False
        if page is not None:
            source = r.inspect(page)
            if old.source == source and old.mode == mode and old.root is not None:
                root = old.root
            else:
                root = book.build(r, source, mode)
                rebuilt = True
            previous = root
            plan = book.request(r, q, root, document=False, sight=True)
        else:
            source, root, previous = (
                (old.source, old.root, old.history) if follow else (None, None, None)
            )
            plan = book.speech.compile_request(r, q, None, mode, sight=True)
        if plan.route != "vision":
            raise ArithmeticError("Missing pictured question")
        target = (
            book.speech.extend(r.proc.tokenizer, previous, plan.target)
            if follow
            else plan.target
        )
        answer, branch = self.workspace.compose(
            r.net, target, previous, limit, callback
        )
        if root is not None:
            if branch is not None:
                root = book.rebase(root, branch)
            elif not rebuilt and old.history is not None:
                root = book.clone(root)

        state = book.State(source, mode if source is not None else None, root, branch)
        about = dict(r.about, notebook=state.report(), opened_page=rebuilt)
        reused = previous.n if previous is not None and not rebuilt else 0
        observed = book.session.View(
            q.picture(), plan.target.planes[-1], q.page, q.glyphs
        )
        result = book.session.Result(
            answer, observed, "reading-desk", len(target.ids), reused, follow, False
        )
        reply = book.sightline.Reply(
            about,
            book.reading.Turn(q, source, False, result),
            mode,
            limit,
            tuple(map(book.field.shape, target.planes)),
        )
        entry = book.speech.Exchange(reply, plan.receipt())
        if self._stamp != book.open_sheet._identity(r):
            raise RuntimeError("The reader changed while writing")
        self._state = state
        return entry


class Conversation(conversation.Conversation):
    """One workspace per live room with response packaging unchanged."""

    def __init__(self, net):
        super().__init__(net)
        with self.gate.turn():
            self.notebook = Notebook(self.gate.base)
