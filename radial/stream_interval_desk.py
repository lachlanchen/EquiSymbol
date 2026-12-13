"""Read from a supplied physical page. No book or title lookup in this mode."""

from __future__ import annotations
from base64 import b64encode
from time import perf_counter

from .stream_visual_answer import Reader
from .stream_selection_input import CELLS, INTERVAL
from .stream_edges import Edges


def attach(agent, card, arm, fit):
    share = (agent, card) if arm != "optical" else None
    net = Reader.load(arm, fit, shared=share)
    info = dict(
        arm=arm,
        fit=fit,
        cells=CELLS,
        interval=INTERVAL,
        selection=sum(v.numel() for v in net.core.layer.parameters()),
        language=0 if not share else sum(v.numel() for v in net.core.net.parameters()),
    )
    return net, info


def select(reader, query, combine):
    source = query.seen.folio
    pair = query.question
    question, document = (source, None) if pair is None else (pair.folio, source)
    n = len(source) + (0 if pair is None else len(question))
    if not len(question) or not len(source) or n > CELLS:
        raise ValueError(f"Use 1–{CELLS} glyphs in total. Received {n}.")
    if combine:
        reply, proof = reader.pooled(question, document)
    else:
        reply, proof = reader.select(question, document), None
    recovered, distance = Edges.receive(reply.edges)
    if any(distance) or recovered.subset(source).strip_labels() != reply.visual.strip_labels():
        raise RuntimeError("Answer differs from the received source")
    record = reply.receipt()
    trace = dict(
        route="passage" if pair is not None else "subject",
        selection=record,
        group=proof,
        code=b64encode(reply.edges).decode("ascii"),
        question=question.fingerprint,
        source=source.fingerprint,
    )
    return reply, trace


def run(desk, body, send):
    from .stream_desk import packet, mark

    t = perf_counter()
    if desk.passage is None:
        raise ValueError("Passage reader is unavailable")
    pooled = body.get("pool", False)
    if (
        not isinstance(pooled, bool)
        or body.get("values") is not None
        or body.get("history")
        or body.get("choices")
        or body.get("bias")
        or body.get("visible") is not None
    ):
        raise ValueError("Use one document and a question")
    agent = desk.agent
    other = mark(agent, body["question"]) if body.get("question") is not None else None
    # Capture raw page rectangles. Discard provisional OCR readings for selection.
    observed = agent.see(mark(agent, body["input"]), other)
    info = desk.inspect_stream(observed)
    if info["fingerprint"] != observed.seen.folio.fingerprint:
        raise RuntimeError("The preview and the reading surface differ")
    s = perf_counter()
    send(dict(event="surface", data=info, capture=s - t))
    if body["op"] == "inspect":
        return
    with agent.guard:
        answer, trace = select(desk.passage, observed, pooled)
        wire = packet(agent.joint, answer.visual, features=desk.features)
    if wire["fingerprint"] != answer.visual.fingerprint or wire["eqg"] != b64encode(
        answer.packet
    ).decode("ascii"):
        raise RuntimeError("Exported a different visual reply")
    end = perf_counter()
    send(
        dict(
            event="result",
            generator="EquiSymbol · " + desk.passage.arm,
            choice="passage",
            raw=None,
            reading=wire["text"],
            trace=trace,
            status="edge",
            output=wire,
            capture=s - t,
            seconds=end - s,
            total=end - t,
        )
    )
