"""One visual conversation rooted in a page or an ordinary question.

Inputs become anonymous strips or positioned glyphs and a residual plane.
The answering notebook sees pictures only. A completed reply supplies the
same physical decisions that were fed back inside the autoregressive loop.
"""

from __future__ import annotations

from time import perf_counter

from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run, reading, reading_notebook
from . import pages, runtime, session


CORE = ("decisions.eqg", "written.eqg", "written.png")


def describe(observation):
    picture = observation.picture()
    return dict(
        rgb=pages.identity(picture),
        size=list(picture.size),
        kind="strip" if observation.page is None else "positioned",
        glyphs=len(observation.glyphs),
        fingerprint=observation.glyphs.fingerprint,
    )


def source_files(source, label):
    """Flat downloadable assets. The EQG holds glyphs, the PNG keeps all other marks."""
    image = source.picture()
    result = {label + ".png": png(image)}
    if len(source.glyphs):
        result[label + ".eqg"] = Carrier.make(lexicon(), source.glyphs).payload
    return result


def display(answer):
    rendered = answer.displayed
    sheet, boxes = print_run.proof(rendered.ink)
    visible = png(sheet)
    runtime.verify(rendered.payload, visible, boxes, rendered.ink)
    decisions = Carrier.make(lexicon(), answer.raw)
    return dict(answer=answer.record(), rectangles=[list(x) for x in boxes]), dict(
        zip(CORE, (decisions.payload, rendered.payload, visible), strict=True)
    )


def replay(record, assets):
    """Rebuild feedback, visible forms and text from the returned stroke tape."""
    from equisymbol.visual_dialogue import surface
    from radial.stream_folio import Folio
    import orjson

    if set(assets) != set(CORE) or any(
        pages.sha(assets[k]) != record["sha256"][k] for k in CORE
    ):
        raise ValueError("Changed reply files")
    raw = reading.opaque(assets["decisions.eqg"])
    trace = record["answer"]
    owner = surface.Surface()
    cursor = 0
    for code, (boundary, n, ties) in zip(
        trace["feedback"], trace["boundaries"], strict=True
    ):
        if owner.closed or n < 0 or ties < 1:
            raise ValueError("Invalid stroke sequence")
        step = surface.Stroke(Folio(raw.cells[cursor : cursor + n]), boundary, ties)
        value = owner.book.receive(step)
        if value != code:
            raise ValueError("Different ink feedback")
        owner.path.append(step)
        owner.ids.append(value)
        owner.closed = value in owner.index.stops
        cursor += n
    if (
        cursor != len(raw)
        or not 1 <= len(owner.path) <= record["limit"]
        or (not owner.closed and len(owner.path) != record["limit"])
    ):
        raise ValueError("Incomplete stream")
    checked, generated = display(owner.finish())
    for k, v in checked.items():
        if orjson.loads(orjson.dumps(v)) != orjson.loads(orjson.dumps(record[k])):
            raise ArithmeticError("Changed reply record")
    if generated != assets:
        raise ArithmeticError("Stroke and display bytes disagree")
    return len(owner.path)


class Conversation:
    """Keep at most one live notebook per application. No text history."""

    def __init__(self, net):
        if net.writer is None:
            raise ValueError("Open a writing session for discussion")
        self.net = net
        self.gate = net.writer._writers.app._gate
        with self.gate.turn():
            self.notebook = reading_notebook.Notebook(self.gate.base)
        self.origin = None
        self.turn = 0

    @property
    def ready(self):
        return self.notebook.history is not None

    def reset(self):
        with self.net.lock:
            self.notebook.close()
            self.origin = None
            self.turn = 0

    def ask(self, question, *, page=None, follow=False, limit=192, show_inputs=True):
        """For a fresh turn pass the whole source. To continue pass the next question alone."""
        with self.net.lock:
            if (
                not isinstance(follow, bool)
                or follow
                and (page is not None or not self.ready)
            ):
                raise ValueError("Start a new conversation before sending a follow-up")
            start = perf_counter()
            q = self.net.writer.see(session.one(question)).read()
            root = (
                self.net.writer.see(session.one(page)).read()
                if page is not None
                else None
            )
            source = self.origin if follow else None if root is None else describe(root)
            query = describe(q)
            incoming = self.notebook.storage()
            seen = perf_counter()
            with self.gate.turn(), self.notebook.tentative():
                item = self.notebook.ask(
                    q,
                    page=root,
                    mode="full2560",
                    follow=follow,
                    sight=True,
                    limit=limit,
                )
                written = perf_counter()
                reply = item.reply
                result = reply.turn.result
                if (
                    item.plan["route"] != "vision"
                    or reply.turn.lexical
                    or result.follow != follow
                ):
                    raise ArithmeticError("The question did not take the visual route")
                if follow and (
                    result.reused == 0 or result.reused != incoming["branch"]
                ):
                    raise ArithmeticError("An earlier answer was not retained")
                if (
                    not follow
                    and result.reused
                    and (root is None or result.reused != incoming["page"])
                ):
                    raise ArithmeticError("A fresh question inherited an earlier reply")
                if reply.turn.question != q or (reply.turn.page is None) != (
                    source is None
                ):
                    raise ArithmeticError("Changed observation")
                if source is not None and describe(reply.turn.page) != source:
                    raise ArithmeticError("Different physical page in the conversation")
                info, files = display(reply.answer)
                out = self.notebook.storage()
                if self.ready and (
                    not reply.answer.complete
                    or out["branch"]
                    != result.prompt_positions + len(reply.answer.feedback) - 1
                ):
                    raise ArithmeticError("Incomplete reply entered the notebook")
                if show_inputs:
                    files.update(source_files(q, "question"))
                    if not follow and root is not None:
                        files.update(source_files(root, "page"))
                position = self.turn + 1 if follow else 1
                report = dict(
                    format="EquiSymbol/Conversation/1",
                    mode="discuss",
                    number=position,
                    arm="original",
                    system=self.net.about,
                    route=item.plan["route"],
                    page=source,
                    question=query,
                    follow=follow,
                    ready=self.ready,
                    storage=out,
                    reused=result.reused,
                    positions=result.prompt_positions,
                    limit=limit,
                    grids=[list(x) for x in reply.grids],
                    **info,
                    sha256={k: pages.sha(blob) for k, blob in files.items()},
                )
                end = perf_counter()
                report.update(
                    seconds=end - start,
                    timing=dict(
                        input=seen - start, read=written - seen, export=end - written
                    ),
                )
            self.turn = position
            self.origin = source
            return runtime.Envelope(report, files)
