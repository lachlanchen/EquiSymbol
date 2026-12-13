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


def attach(agent, pointer, outlines, fit):
    if pointer is None:
        raise ValueError("Load a passage reader for the unified visual desk")
    optical = OpticalReader.load(fit)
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
    return DeskReader(bridge, pen, fit), card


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


def read(desk, body, reader):
    from .stream_desk import b64, decode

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
    policy = body.get("read", "exact")
    threshold = body.get("threshold", 0.95)
    chosen = entry.decide(policy, threshold)
    inp = entry.materialize(bridge.joint, policy, threshold)
    r = entry.eyes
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
    return selected, witness, inp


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
    limit = require_int(body.get("limit", 192), 1, 512)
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
    if mixed or partner:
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
    if task not in ("inspect", "select", "ask", "zh", "en"):
        raise ValueError("Unknown action")
    t = perf_counter()
    with desk.agent.guard:
        details, witness, view = read(desk, body, reader)
        prompt = question(desk, body)
        send(dict(event="glyphs", details=details, seconds=perf_counter() - t))
        if task == "inspect":
            return
        if task == "select":
            response = select(desk, prompt, witness, view)
        else:
            response = create(desk, reader, prompt, view, body, send)
    send(dict(event="answer", data=response, total=perf_counter() - t))
