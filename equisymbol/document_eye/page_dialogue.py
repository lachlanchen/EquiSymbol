"""Use question resolution when the page is already in the visual transcript.

The ordinary session still owns the page, branch, rollback, lock and stopping
rules. Standalone images stay at document resolution.
"""

import torch
from equisymbol.visual_dialogue import reading_notebook as book, prompt
from . import conversation


def request(proc, query):
    image = query.picture()
    view = book.field.plane(proc, image, prompt.ASK)
    ids = prompt.script(proc.tokenizer, [None, prompt.SINGLE], [view.length])
    planned = book.mixed.Plan(prompt.Prompt(ids, (view,)), "vision")
    return image, planned


class Notebook(book.Notebook):
    @torch.inference_mode()
    def _answer(self, parts, page, mode, follow, sight, document, limit, callback):
        r, old = self.reader, self._state
        if not (
            follow is True
            and page is None
            and mode == "full2560"
            and old.mode == mode
            and old.root is not None
            and old.source is not None
            and old.history is not None
            and sight is True
            and document is False
        ):
            return super()._answer(
                parts, page, mode, follow, sight, document, limit, callback
            )
        if self._stamp != book.open_sheet._identity(r):
            raise RuntimeError("The visual reader changed")
        limit = 192 if limit is None else limit
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Choose 1 to 512 decisions")
        q = r.compose(*parts)
        image, plan = request(r.proc, q)
        previous = old.history
        target = book.speech.extend(r.proc.tokenizer, previous, plan.target)
        result, branch = book.speech.compose(r.net, target, previous, limit, callback)
        root = (
            book.rebase(old.root, branch)
            if branch is not None
            else book.clone(old.root)
        )
        state = book.State(old.source, old.mode, root, branch)
        about = dict(r.about, notebook=state.report(), opened_page=False)
        seen = book.session.View(image, plan.target.planes[0], q.page, q.glyphs)
        turn = book.reading.Turn(
            q,
            old.source,
            False,
            book.session.Result(
                result, seen, "reading-desk", len(target.ids), previous.n, True, False
            ),
        )
        reply = book.sightline.Reply(
            about, turn, mode, limit, tuple(map(book.field.shape, target.planes))
        )
        exchange = book.speech.Exchange(reply, plan.receipt())
        if self._stamp != book.open_sheet._identity(r):
            raise RuntimeError("The reader changed while writing")
        self._state = state
        return exchange


class Conversation(conversation.Conversation):
    """Keep the current page in view. Clear its history on reset."""

    def __init__(self, net):
        super().__init__(net)
        with self.gate.turn():
            self.notebook = Notebook(self.gate.base)
