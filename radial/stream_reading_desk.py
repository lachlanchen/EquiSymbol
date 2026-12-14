"""One local interface for pictures, typed text and intermediate representations."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import torch

from .stream_edges import Edges
from .stream_folio import Folio
from .stream_intermediate import Bridge, NativePen, replace_row, save_observations
from .stream_ink_sheet import unpack, sheet, InvalidPage
from .stream_optical_words import OpticalReader
from .stream_selection_input import CELLS
from .stream_selection_base import lexicon
from .stream_visible_decode import Writer


@dataclass
class DeskReader:
    bridge: Bridge
    native: NativePen
    fit: str
    layout: object | None = None
    language: object | None = None
    open_modes: dict | None = None
    open_page: object | None = None


def attach(agent, pointer, outlines, fit):
    if pointer is None:
        raise ValueError("Load a passage reader for the unified visual desk")
    from . import stream_cut_reader as cuts

    optical = cuts.restore(fit) if fit == cuts.PIN else OpticalReader.load(fit)
    bridge = Bridge(agent.joint, optical, outlines.eyes if outlines else None)
    pen = NativePen(agent.joint, agent.model.language, lexicon()[0])
    layer = optical.layer
    card = dict(
        code=fit,
        mode=optical.label,
        alphabet=optical.digest,
        characters=len(optical.alphabet),
        parameters=sum(v.numel() for v in layer.parameters()) if layer else 0,
        camera=sum(v.numel() for v in optical.camera.parameters()),
        width=384,
    )
    from .stream_open_desk import available

    card["open_print"] = available() if fit == cuts.PIN else {}
    return DeskReader(bridge, pen, fit, open_modes=card["open_print"]), card


def capture(desk, value):
    from .stream_desk import bounded, decode, mark

    if isinstance(value, dict) and set(value) == {"sheet"}:
        return bounded(unpack(decode(value["sheet"])))
    if isinstance(value, dict) and set(value) == {"print"}:
        if desk.outlines is None:
            raise ValueError("Visible typeface unavailable")
        page = capture(desk, {"text": value["print"]})
        return bounded(desk.outlines.eyes.display(desk.agent.joint, page, all_letters=True))
    obj = mark(desk.agent, value)
    if isinstance(obj, str):
        if len(obj) > 4096:
            raise ValueError("This reader takes up to 4,096 glyphs")
        return bounded(desk.agent.joint.alphabet.spelling.render(obj.encode()))
    if isinstance(obj, Folio):
        return bounded(obj)
    if isinstance(value, dict) and set(value) == {"eqg"}:
        return bounded(desk.agent.joint.read(obj).cells)
    # The automatic camera may already know the page format. Its provisional
    # spelling is kept separate and never used as a label for this layer.
    return bounded(desk.agent.see(obj).seen.folio)


def marked(desk, surface):
    from .stream_desk import b64, packet

    p = packet(desk.agent.joint, surface)
    try:
        p["html"] = b64(sheet(surface)) if len(surface) else None
    except InvalidPage:
        p["html"] = None
    from .stream_desk import png

    # Grid previews use the original palette and no browser font. Keep the
    # archive as the full-resolution source, including alpha and dimensions.
    slots = {}
    images = []
    for info, g in zip(p["items"], surface.cells, strict=True):
        key = g.digest
        if key not in slots:
            slots[key] = len(images)
            images.append(b64(png(g.visual(48))))
        info["tile"] = slots[key]
    p["tiles"] = images
    return p


def decorate(desk, answer):
    if desk.outlines is None:
        return answer
    return desk.outlines.eyes.display(desk.agent.joint, answer)


def marked_file(joint, view):
    from .stream_exchange import dumps
    from .stream_desk import b64, OUT

    raw = dumps(joint.encode(view))
    if len(raw) > OUT:
        raise ValueError("Use a smaller image for the browser")
    return b64(raw)


def lines(desk, value):
    """The camera that supplies its own geometry is the only source of line metadata."""
    from .stream_desk import bounded, mark
    from .stream_paper_reader import photograph

    if not isinstance(value, dict) or set(value) != {"image"}:
        raise ValueError("Line reading requires a complete page image")
    from .stream_desk import b64, png
    from PIL import Image

    shot = photograph(desk.agent, mark(desk.agent, value))
    page = bounded(shot.folio)
    plane = shot.plane
    proxy = plane.copy()
    proxy.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    return page, dict(
        size=plane.size,
        turns=int(shot.view.orientation.turns),
        deskew=float(shot.view.deskew),
        preview=b64(png(proxy)),
    )


def read(desk, body, reader):
    from .stream_desk import b64, decode

    policy = body.get("read", "exact")
    if policy in ("scalar", "illustrated"):
        from .stream_open_desk import read as read_page

        return read_page(desk, body, reader)
    printed = policy in ("lines", "camera", "cuts")
    if printed:
        witness, plane = lines(desk, body["input"])
    else:
        witness = capture(desk, body["input"])
    bridge = reader.bridge
    blob = decode(body["observation"]) if "observation" in body else None
    entry = bridge.interpret(witness, blob)
    if "substitute" in body:
        edit = body["substitute"]
        if not isinstance(edit, dict) or set(edit) != {"at", "from"}:
            raise ValueError("Indicate the source and destination")
        src = edit["from"]
        if isinstance(src, int) and not isinstance(src, bool):
            if not 0 <= src < len(witness):
                raise ValueError("Missing source position")
            row = entry.features[src : src + 1]
        else:
            proposal = capture(desk, src)
            if len(proposal) != 1:
                raise ValueError("Supply just one glyph as a donor")
            (row,) = bridge.reader.observe([proposal])
        altered = replace_row(entry.features, edit["at"], row)
        entry = bridge.interpret(witness, altered)
    threshold = body.get("threshold", 0.0 if printed else 0.95)
    r = entry.eyes
    layout = None
    if printed:
        from .stream_page_reading import layout as flow, PIN, resolve
        from .read_lines import MODEL

        if reader.layout is None:
            reader.layout = flow.Model.load(PIN, MODEL / "flow")
        if policy == "cuts":
            from .stream_cut_reader import from_estimates

            if bridge.reader.label != "cuts":
                raise ValueError("The cut reader is unavailable")
            proposal = from_estimates(reader.layout, witness, r, threshold)
        else:
            proposal = resolve(
                reader.layout,
                witness,
                "learned" if policy == "lines" else "camera",
                confidence=threshold,
                replace={i: r.letters[i] for i in entry.changed},
            )
        chosen = proposal.original_order()
        inp = proposal.surface(bridge.joint)
        layout = proposal.record()
        layout.update(
            weights=PIN,
            eqg=marked_file(bridge.joint, inp),
            sensor="crops" if policy == "cuts" else "line",
        )
    else:
        chosen = entry.decide(policy, threshold)
        inp = entry.materialize(bridge.joint, policy, threshold)
    data = save_observations(r.original, r.alphabet, entry.features)
    show = marked(desk, witness)
    if show["fingerprint"] != r.original.fingerprint:
        raise ArithmeticError("Changed physical evidence")
    selected = dict(
        policy=policy,
        threshold=threshold,
        reader=bridge.reader.label,
        fit=reader.fit,
        exact=entry.exact,
        candidate=r.letters,
        probability=r.probability,
        rival=r.rival,
        code=b64(r.data),
        assigned=chosen,
        changed=entry.changed,
        alphabet=r.alphabet,
        capture=show,
        observation=b64(data),
        matrix=sha256(data).hexdigest(),
        used=inp.fingerprint,
    )
    if layout is not None:
        selected.update(layout=layout, plane=plane)
    return selected, witness, inp


def picture_question(desk, body, reader):
    """Accept a second visual stream without passing an estimated spelling as the question."""
    from .stream_quote_page import Page

    value = body["question_input"]
    if (
        body.get("task") != "select"
        or body.get("reader") not in ("native", "partner", "image", "glyphs", "complete")
        or body.get("question", "") != ""
    ):
        raise ValueError("Choose either a typed question or a pictured one for selection")
    if (
        not isinstance(value, dict)
        or len(value) != 1
        or next(iter(value)) not in ("image", "sheet", "eqg")
    ):
        raise ValueError("Load a question image, original sheet or glyph stream")
    if "image" in value:
        rule = "cuts" if reader.bridge.reader.label == "cuts" else "lines"
        details, witness, _ = read(desk, dict(input=value, read=rule, threshold=0.0), reader)
        positions = details["layout"]["positions"]
        keep = set(positions)
        if any(
            g.method != "layout" or g.box is not None
            for i, g in enumerate(witness.cells)
            if i not in keep
        ):
            raise ValueError("Missing a question picture in the reading order")
    else:
        witness = capture(desk, value)
        positions = None
        rule = "stream" if "eqg" in value else "sheet"
    page = Page.prepare(witness, positions)
    page.check()
    q = page.cells
    return q, dict(
        method=rule, source=witness.fingerprint, positions=page.positions, marks=marked(desk, q)
    )


def question(desk, body):
    text = body.get("question", "")
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("Use a short question")
    if not text.strip():
        return None
    return desk.agent.joint.alphabet.spelling.render(text.encode())


def select(desk, prompt, witness, view):
    """The language view predicts two coordinates. Receive them on the actual photo."""
    from .stream_desk import b64

    if not prompt or len(view) + len(prompt) > CELLS or len(view) != len(witness):
        raise ValueError(f"A question and page together must fit within {CELLS} glyphs")
    choice = desk.passage.select(prompt, view)
    edge, distance = Edges.receive(choice.edges)
    if any(distance):
        raise ValueError("Damaged position code")
    output = edge.subset(witness)
    if edge.subset(view).strip_labels() != choice.visual.strip_labels():
        raise ArithmeticError("Selected positions changed")
    return dict(
        route="select",
        stop="edge",
        left=choice.left,
        right=choice.left + len(output),
        probability=choice.score,
        edges=b64(choice.edges),
        answer=marked(desk, output),
        spelling=choice.projection,
        source=witness.fingerprint,
    )


def prompt_page(joint, view, prompt, task):
    def words(s):
        return joint.alphabet.spelling.render(s.encode()).cells

    if task in ("en", "zh"):
        language = "Translate into English." if task == "en" else "请翻译成中文。"
        return Folio(words(language + "\n") + view.cells)
    if task in ("answer-en", "answer-zh"):
        if not prompt:
            raise ValueError("Supply a question about this page")
        suffix = "Answer briefly using the passage." if task == "answer-en" else "请根据原文简短回答。"
        return Folio(view.cells + words("\n") + prompt.cells + words("\n" + suffix))
    if task == "ask":
        if prompt is None:
            return view
        return Folio(view.cells + words("\n") + prompt.cells)
    raise ValueError("Choose a translation or a question")


def create(desk, reader, prompt, view, body, send):
    from .stream_desk import b64, png, require_int

    mode = body["task"]
    policy = body.get("policy", "path")
    if policy not in ("path", "mass"):
        raise ValueError("Unknown output rule")
    joint = desk.agent.joint
    limit = require_int(body.get("limit", 48 if mode in ("answer-en", "answer-zh") else 192), 1, 512)
    index = 0

    def show(k, v):
        nonlocal index
        # No feedback identifier exists yet. This message carries visible pixels only.
        if index != k:
            raise ArithmeticError("Gap in the physical stream")
        index += 1
        send(
            dict(
                event="strokes",
                step=k,
                end=v.boundary,
                tiles=[b64(png(g.original())) for g in v.surface.cells],
            )
        )

    mixed = any(joint.known(g) is None for g in view.cells)
    partner = body.get("partner", False)
    if not isinstance(partner, bool):
        raise ValueError("Select an available language backbone")
    lens = body.get("language_input")
    frame = None
    if lens is not None:
        from .stream_page_language import PageLanguage
        from .stream_language_view import framed
        from .stream_desk import decode

        # The adapted picture writer and this lexical reader have different
        # output alphabets. Never silently exchange them.
        host = desk.agent.partner
        if partner or host is None or getattr(host, "basis", None) != "direct":
            raise ValueError("Choose one locally installed language model")
        if policy != "path":
            raise ValueError("The separate language view requires lexical path decoding")
        blob = None
        if lens in ("photo", "combined"):
            inp = body.get("input")
            if not isinstance(inp, dict) or set(inp) != {"image"}:
                raise ValueError("Use a complete page image for this view")
            blob = decode(inp["image"])
        pieces = framed(joint, view, prompt, mode, lens, blob)
        if pieces.positions and not host.visual_parameters:
            raise ValueError("No visual encoder installed")
        if reader.language is None:
            reader.language = PageLanguage(host)
        q = pieces.prepare(reader.language)
        reply = reader.language.generate(q, limit=limit, show=show)
        raw = Folio(tuple(c for v in reply.strokes for c in v.surface.cells))
        final = reply.reading
        trace = tuple((len(v.surface), v.boundary) for v in reply.strokes)
        text, status, signals = reply.text, reply.stop, reply.feedback
        trim, supplied = 0, len(q.ids)
        frame = pieces.describe()
        route = "language-" + lens
    elif mixed or partner:
        name = "glyph-chat" if partner else "reference"
        if name not in desk.writers:
            raise ValueError("Requested decoder is unavailable")
        w = desk.optical_decoders.get(name)
        if w is None:
            w = Writer(desk.writers[name])
            desk.optical_decoders[name] = w
        if mode == "ask" and mixed:
            actual = view
            other = prompt
        else:
            actual = prompt_page(joint, view, prompt, mode)
            other = None
        turn = w.render(actual, other, limit=limit, policy=policy, output=show)
        raw = turn.physical()
        final = turn.visual
        trace = tuple((len(x.surface), x.boundary) for x in turn.ink)
        field = turn.result
        text = field.raw
        status = field.stop
        signals = tuple(field.actions)
        route = "partner" if partner else "illustrated"
        trim = 0
        supplied = len(turn.prompt)
    else:
        actual = prompt_page(joint, view, prompt, mode)
        reply = reader.native.generate(actual, limit=limit, policy=policy, listen=show)
        route = "native"
        raw, final, signals = reply.before, reply.visual, reply.ids
        trace, text, status = reply.ends, reply.text, reply.stops
        supplied, trim = reply.prompt, reply.dropped
    if len(signals) != index or len(trace) != index or sum(n for n, _ in trace) != len(raw):
        raise ArithmeticError("Mismatched output events")
    display = decorate(desk, final)
    return dict(
        route=route,
        stop=status,
        before=marked(desk, raw),
        answer=marked(desk, display),
        canonical=final.fingerprint,
        feedback=list(signals),
        **(dict(input_view=frame) if frame is not None else {}),
        boundaries=trace,
        spelling=text,
        context=supplied,
        dropped=trim,
    )


@torch.inference_mode()
def run(desk, body, send):
    reader = getattr(desk, "interpretation", None)
    if reader is None:
        raise ValueError("No reading layer attached")
    task = body.get("task", "inspect")
    if task not in ("inspect", "select", "ask", "zh", "en", "answer-en", "answer-zh"):
        raise ValueError("Unknown action")
    t = perf_counter()
    with desk.agent.guard:
        details, witness, view = read(desk, body, reader)
        query_pixels = None
        if "question_input" in body:
            prompt, query_pixels = picture_question(desk, body, reader)
        else:
            prompt = question(desk, body)
        send(dict(event="glyphs", details=details, seconds=perf_counter() - t))
        if task == "inspect":
            return
        if task == "select" and body.get("reader") is not None:
            from .stream_quote_desk import select as extract

            response = extract(
                desk,
                body["reader"],
                prompt,
                witness,
                details,
                compare=body.get("compare_attention", False),
                strokes=body.get("stroke_vote", False),
            )
        elif task == "select":
            layout = details.get("layout")
            if layout is None:
                response = select(desk, prompt, witness, view)
            else:
                positions = layout["positions"]
                slim = witness.take(positions)
                response = select(desk, prompt, slim, view)
                picked = positions[response["left"] : response["right"]]
                if witness.take(picked).fingerprint != response["answer"]["fingerprint"]:
                    raise ArithmeticError("Quotation changed an original rectangle")
                response.update(original_positions=picked, original=witness.fingerprint)
        else:
            response = create(desk, reader, prompt, view, body, send)
    if query_pixels is not None:
        response["pictured_question"] = query_pixels
    send(dict(event="answer", data=response, total=perf_counter() - t))
