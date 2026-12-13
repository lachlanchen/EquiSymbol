"""Loopback view of the glyph path. Menu requests never include a token ID.

No per-user session is stored on the server. A replay starts from the
original document. It has to reach the same physical prefix and choose a
picture that the current distribution actually offered at that fork.
"""

from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict, replace
import hashlib
import re

import orjson

from .stream_book_camera import Plate
from .stream_folio import png
from .stream_studio import pack_page
from .stream_visible_decode import Writer
from .stream_visible_law import BOUNDARIES


def preview(glyph):
    # This is a preview only. The full-resolution lossless stream is separate.
    return b64encode(png(glyph.visual(44))).decode("ascii")


class Microscope:
    def __init__(self, policy, fingerprint, edits=()):
        if policy not in ("path", "mass"):
            raise ValueError("Expected path or mass")
        if not isinstance(edits, (tuple, list)) or len(edits) > 32:
            raise ValueError("Use at most 32 visible choices")
        self.edits = {}
        for x in edits:
            if (
                not isinstance(x, dict)
                or set(x) != {"edge", "prefix", "at"}
                or not isinstance(x["at"], int)
                or isinstance(x["at"], bool)
                or x["at"] <= max(self.edits, default=-1)
                or any(
                    not isinstance(x[k], str) or not re.fullmatch("[0-9a-f]{64}", x[k])
                    for k in ("edge", "prefix")
                )
            ):
                raise ValueError("Invalid visible choice")
            self.edits[x["at"]] = x
        self.index = 0
        self.hash = hashlib.sha256(fingerprint)
        self.frames = []
        self.tiles = {}
        self.policy = policy

    def watch(self, t, prefix, menu):
        key = self.hash.hexdigest()
        options = []
        visible = {}

        def remember(edge, logp):
            name = edge.digest()
            if name in visible:
                return
            if edge.cell is not None and name not in self.tiles:
                self.tiles[name] = preview(edge.cell)
            options.append((name, logp))
            visible[name] = edge

        peak = menu._book.edge(menu.peak)
        if menu.fanout > 1:
            for edge, logp in menu.top(4):
                remember(edge, logp)
        remember(peak, menu.logmass(menu.peak))
        edit = self.edits.get(self.index)
        choice = None
        if edit is not None:
            choice = visible.get(edit["edge"])
            if edit["prefix"] != key or choice is None or choice.cell is None:
                raise ValueError("The visible prefix or offered alternatives changed")
        actual = choice or (peak if self.policy == "path" else menu._book.edge(menu.mode))
        chosen = actual.digest()
        if chosen not in visible:
            raise ArithmeticError("Missing visible choice")
        self.frames.append(dict(step=t, local=len(prefix), prefix=key, options=options, chosen=chosen))
        self.hash.update((chosen + "/").encode("ascii"))
        self.index += 1
        return choice

    def check(self, impressions):
        offset = 0
        for t, y in enumerate(impressions):
            for j, b in enumerate(y.steps):
                f = self.frames[offset]
                if (
                    (f["step"], f["local"], f["chosen"]) != (t, j, b.label)
                    or b.edited != (offset in self.edits)
                    or dict(f["options"])[b.label] != b.logp
                ):
                    raise ArithmeticError("Visible menu differs from the actual response")
                f.update(asdict(b))
                offset += 1
        if offset != self.index or offset <= max(self.edits, default=-1):
            raise ValueError("Reply ended before the edited mark")
        return dict(
            policy=self.policy,
            frames=self.frames,
            images=self.tiles,
            edited=bool(self.edits),
            boundaries=list(BOUNDARIES),
        )


class PageWriter(Writer):
    """Capture the exact document handed to render, including duplicates."""

    def __init__(self, parent):
        self.agent, self.index, self.writer = parent.agent, parent.index, parent.writer
        self.native, self.joint = parent.native, parent.joint
        self.article = None

    def render(self, document, *args, **kwargs):
        self.article = document
        return super().render(document, *args, **kwargs)


def drawing_reply(desk, link, q, obj, send):
    """Choose the source once, independent of the selected drawing policy."""
    from .stream_drawing_desk import compose

    if obj["route"] not in desk.optical_decoders or obj["visible"] not in ("path", "mass"):
        raise ValueError("Unknown illustrated decoder")
    if obj.get("bias") is not None or obj.get("values") is not None:
        raise ValueError("Use a visual choice or a standard score edit")
    if not link[1].accepted:
        if obj.get("choices", []) != []:
            raise ValueError("No drawing alternatives for a retained original")
        return compose(desk, link, q, obj, send)
    return run(desk, q, obj, send, drawing=link)


def run(desk, q, obj, send, *, drawing=None):
    from .stream_desk import packet, require_int

    name = obj["route"]
    policy = obj["visible"]
    if name not in desk.optical_decoders:
        raise ValueError("This model does not expose the pixel menu")
    if obj.get("values") is not None or obj.get("bias") is not None:
        raise ValueError("Open a complete page or use the standard decoder for score edits")
    limit = 256 if name == "reference" else require_int(obj.get("limit", 128), 1, 512)
    # Bind the request, including camera mode and all history, but not an HTTP id.
    key = {
        k: obj.get(k)
        for k in (
            "input",
            "question",
            "route",
            "visible",
            "references",
            "history",
            "capture",
            "keep_ink",
            "project_outlines",
        )
    }
    title_model = obj.get("catalogue", "standard")
    if title_model not in ("standard", "native"):
        raise ValueError("Unknown catalogue reader")
    if title_model == "native":
        if name != "glyph-chat" or "reference" not in desk.optical_decoders:
            raise ValueError("The joint catalogue requires both writers")
        key["catalogue"] = title_model
    key.update(model=desk.signature, limit=limit)
    if drawing is not None:
        key.update(visual_index=drawing[1].report())
    view = Microscope(policy, orjson.dumps(key, option=orjson.OPT_SORT_KEYS), obj.get("choices", []))
    # Cached alphabet and model, request-local state, no second weight load.
    writer = desk.optical_decoders[name]
    if writer is None:
        writer = Writer(desk.writers[name])
        desk.optical_decoders[name] = writer
    session = PageWriter(writer)
    agent = writer.agent
    source = q.seen.folio
    consult = True if writer.native else obj.get("references", True)
    if not isinstance(consult, bool):
        raise ValueError("Invalid library switch")
    consult = bool(
        consult
        and agent.model.shelf is not None
        and q.question is None
        and not isinstance(q.seen, Plate)
        and all(writer.joint.known(g) is not None for g in source.cells)
    )

    original_ink = []

    def show(t, impression):
        original_ink.extend(impression.surface.cells)
        # The network has chosen the marks. Writer.Pen has not read an address yet.
        send(
            dict(
                event="marks",
                step=t,
                marks=[view.tiles[g.digest] for g in impression.surface.cells],
                boundary=impression.boundary,
            )
        )

    combined = None
    request = dict(limit=limit, policy=policy, visit=view.watch, output=show)
    try:
        if drawing is not None:
            from .stream_dialogue_binding import display

            hyp = drawing[1]
            if q.question is None or not hyp.accepted or hyp.page is None:
                raise ValueError("The selected drawing needs a question and a readable page")
            with agent.guard:
                cells = display(writer.joint, agent.model.shelf, hyp.page).surface
                page_cells = writer.joint.transfer(cells)[0].cells
                question = writer.joint.transfer(q.question.folio)[0].cells
                if not len(question):
                    raise ValueError("Supply a question")
                answer = replace(
                    session.render(page_cells, question, history=q.history, **request),
                    route="visual_index",
                    title=hyp.page.head,
                )
        elif consult and title_model == "native":
            from .stream_joint_consultation import ConsultationWriter

            combined = ConsultationWriter(desk.writers["reference"], session).answer(q, **request)
            answer = combined.reply
            if answer is None:
                raise LookupError("No article found for the model's title")
        else:
            answer = session.answer(q, consult=consult, **request)
    except LookupError as exc:
        if str(exc) == "No article found for the model's title":
            raise ValueError(
                "No entry for the predicted title. Supply a page or try a question about another word."
            ) from exc
        raise
    menus = view.check(answer.ink)
    f = answer.physical()
    result = answer.result
    found = answer.route in ("library", "native catalogue", "visual_index")
    shelf = agent.model.shelf
    page = drawing[1].page if drawing is not None else (shelf.lookup(answer.title) if found else None)
    comparison = combined.evidence if combined is not None else None
    if combined is None and session.article is not None and (found or answer.route == "supplied"):
        from .stream_source_evidence import examine

        comparison = examine(writer.joint, shelf, session.article, answer.visual)
    paper = None
    if obj.get("ink_sheet") is True and len(f):
        from .stream_ink_sheet import InvalidPage, sheet
        from .stream_folio import Folio

        # Use only the untouched visual events, never a regenerated spelling.
        glyphs = Folio(tuple(original_ink))
        if glyphs.fingerprint != f.fingerprint:
            raise ArithmeticError("Output differs from the emitted ink")
        try:
            paper = sheet(glyphs).decode("utf-8")
        except InvalidPage:
            # The complete .eqg remains available when a page exceeds the HTML budget.
            pass
    pre = packet(writer.joint, f, detail=False)
    if paper is not None:
        pre["paper"] = paper
    speaker = "EquiSymbol" if writer.native else "EquiSymbol + Qwen"
    trace = dict(
        route=answer.route,
        found=found,
        key=answer.title,
        source_comparison=comparison,
        valid_utf8=result.valid_utf8,
        addresses=result.addresses,
        source=[g.digest for g in answer.source.cells],
        actions=result.actions,
        policy=policy,
        visual=f.fingerprint,
        choices=obj.get("choices", []),
        decisions=answer.certificate(),
    )
    if drawing is not None:
        selected = [answer.source.cells[i].digest for i in result.addresses]
        original = {cell.digest for cell in answer.source.cells}
        if [cell.digest for cell in answer.visual.cells if cell.digest in original] != selected:
            raise RuntimeError("Emitted drawings differ from their recorded addresses")
        trace.update(
            writer=drawing[0].kind,
            raw=result.raw,
            reading=result.projection,
            stop=result.stop,
            rendered=answer.visual.fingerprint,
            record=session.article.fingerprint,
            consultation=drawing[1].report(),
            projected=True,
            selections=[dict(sha=d) for d in selected],
        )
    return dict(
        generator=speaker + " · " + policy,
        choice=name,
        status=result.stop,
        raw=result.raw,
        reading=answer.visual.project(),
        trace=trace,
        output=packet(writer.joint, answer.visual, features=desk.features),
        pre=pre,
        menu=menus,
        citations=pack_page(shelf, page) if found else None,
        article=packet(writer.joint, session.article, features=desk.features) if found else None,
    )
