"""Optional passage actions on original glyphs in the local reading room."""

from __future__ import annotations
from .stream_passage_pointer import Reader, OPTICAL
from .stream_quote_page import Page, answer


def attach(agent, card, pairs):
    installed = {}
    receipts = {}
    shared = {}
    pairs = list(pairs)
    for mode, fit in sorted(pairs, key=lambda p: p[0] == "complete"):
        if mode in installed or mode not in ("native", "partner", "image", "glyphs", "complete"):
            raise ValueError("Select each reader at most once")
        if mode == "glyphs":
            from .stream_interval_asset import FIT, load

            if fit != FIT:
                raise ValueError("Use the released glyph selector")
            engine = load()
            installed[mode] = engine
            receipts[mode] = dict(
                fit=FIT,
                device="cpu",
                selector_reads_names=False,
                parameters=sum(v.numel() for m in (engine.layer, engine.eye) for v in m.parameters()),
            )
            continue
        if mode == "complete":
            from .stream_quote_evidence import FIT

            if fit != FIT or "native" not in installed or receipts["native"]["fit"] != FIT:
                raise ValueError("Full spelling evidence requires the original native reader")
            installed[mode] = installed["native"]
            receipts[mode] = dict(**receipts["native"], shared="native", probability_is_upper=True)
            continue
        if mode == "partner":
            partner = agent.partner
            if partner is None:
                raise ValueError("Install the local visual partner to use its attention")
            device = next(partner.net.model.language_model.parameters()).device
            args = {"partner": partner}
        elif mode == "native":
            device = next(agent.model.language.parameters()).device
            args = {"shared": (agent, card)}
        else:
            device = "cpu"
            args = {}
        model = Reader.load(mode, fit, device=device, eye=shared.get(str(device)), **args)
        shared[str(device)] = model.eye
        installed[mode] = model
        receipts[mode] = dict(
            fit=fit,
            reading=OPTICAL,
            device=str(device),
            parameters=sum(v.numel() for v in model.layer.parameters()),
        )
    return installed, receipts


def select(desk, key, prompt, witness, details, *, compare=False, strokes=False):
    from .stream_reading_desk import marked
    from .stream_desk import b64

    if not prompt:
        raise ValueError("Ask a question about the passage")
    models = getattr(desk, "source_readers", {})
    if not isinstance(key, str) or key not in models:
        raise ValueError("No such reader is installed")
    if details.get("changed"):
        raise ValueError("Restore the original observations before using the image reader")
    if not isinstance(compare, bool):
        raise ValueError("Invalid comparison mode")
    engine = models[key]
    log = None
    if not isinstance(strokes, bool):
        raise ValueError("Use true or false for stroke votes")
    if strokes:
        if key not in getattr(desk, "stroke_sensors", {}):
            raise ValueError("Stroke votes are unavailable for this reader")
        sensor = desk.stroke_sensors[key]
        engine, log = sensor.attach(engine, desk.extensions["quote"][key]["fit"])
    layout = details.get("layout")
    positions = None
    if layout is not None:
        positions = layout["positions"]
        kept = set(positions)
        if any(
            g.method != "layout" or g.box is not None
            for i, g in enumerate(witness.cells)
            if i not in kept
        ):
            raise ValueError("Cannot discard a source picture")
    page = Page.prepare(witness, positions)
    if key in ("glyphs", "complete") and (compare or strokes):
        raise ValueError("Choose a single selection rule")
    if key == "glyphs":
        from .stream_interval_asset import send

        return send(desk, engine, prompt, page)
    bounds = None
    if key == "complete":
        from .stream_quote_evidence import read

        choice, bounds = read(engine, Page.prepare(prompt), page)
    else:
        response = answer(engine, Page.prepare(prompt), page, compare=compare)
        choice = response[key]
    selected = choice.marks
    words = choice.reading
    delivery = marked(desk, selected.visual)
    if delivery["fingerprint"] != selected.visual.fingerprint:
        raise ValueError("Different reply image in transit")
    test = None
    if compare:
        rival = response[key + "-suppressed"]
        test = dict(
            positions=rival.positions,
            score=rival.marks.score,
            reading=rival.reading,
            packet=rival.marks.visual.fingerprint,
            same=choice.positions == rival.positions,
            same_picture=rival.marks.visual.strip_labels() == selected.visual.strip_labels(),
        )
    trace = choice.trace() | dict(positions=page.positions)
    if bounds is not None:
        trace["complete"] = bounds
    if log is not None:
        trace["stroke_vote"] = sensor.receipt | log.report(
            choice.question_guess, choice.document_guess, page.positions
        )
    return dict(
        route="select",
        reader=key,
        stop="edge",
        edges=b64(selected.edges),
        selection=trace,
        answer=delivery,
        spelling=words,
        left=selected.left,
        right=selected.left + len(choice.positions),
        probability=selected.score,
        runner_up=selected.next_score,
        source=selected.source,
        original_positions=choice.positions,
        original=choice.source,
        estimated_question=choice.question_guess,
        estimated_source=choice.document_guess,
        estimated_answer=words,
        windows=choice.windows,
        comparison=test,
    )
