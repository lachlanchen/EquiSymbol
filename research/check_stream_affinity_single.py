"""Exercise two unmodified public interfaces on actual one-picture prompts."""

from __future__ import annotations
from dataclasses import asdict
import sys
import time
import torch
from radial.stream_unified import Model
from radial.stream_folio import Folio
from radial.stream_exchange import dumps, loads
from radial.stream_affinity import AffinityWriter, joined
from radial.stream_mixed_writer import Writer, prepare, measure, Prompt
from research.package_stream_chat import DEPLOY
from research.stream_practice_panel import load
from research.stream_legend import sha, read, write
from research.emit_stream_affinity import PUBLIC, LOCAL, save_rows
from research.emit_stream_inline import cpu, receipt

PLAN = PUBLIC / "single.md"
RESULT = PUBLIC / "single.json"
SCORES = PUBLIC / "result.json"
ARCHIVE = LOCAL / "lone.jsonl.gz"
MODEL = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
MIXED = "4b4529032531791172ba0748612b5500126a74c205b65e6167116518236a3294"
PANEL = "303ac4658fe05d9e5a7ddf9938ce88f7bf08b50e222bcdc23f5be96a8d0029a4"
ASK = "Return the image exactly once. Give just the picture."


def audit(agent, old, new, picture, hide):
    source = Folio((picture.anonymous(),))
    m = prepare(agent.joint, source, ASK)
    bound = m.bind(agent.joint)
    a, _ = measure(old.reader.model, m.images, old.reader.views)
    b, _ = measure(new.metric, m.images, new.reader.views)
    ordinary = Prompt.from_bound([bound], "cpu", a)
    extra = joined([bound], "cpu", a, b)
    for x in [ordinary, extra]:
        if x.occurrences.present.sum() != 1 or x.occurrences.cues().count_nonzero():
            raise ValueError("Nonzero same-example retrieval")
    first = old(source, ASK, limit=16, hide=hide)
    second = new(source, ASK, limit=16, hide=hide)
    if (
        first.steps != second.steps
        or first.result != second.result
        or first.occurrences != second.occurrences
    ):
        raise ArithmeticError("Lone image changed")
    stream = first.result.visual
    coded = agent.joint.encode(stream)
    restored = agent.joint.read(loads(dumps(coded), agent.joint))
    if restored.cells != stream:
        raise ValueError("Wire changed picture")
    raw = [g for g in stream.cells if g.text is None]
    ok = len(raw) == 1 and (raw[0].width, raw[0].height, raw[0].rgba) == (
        picture.width,
        picture.height,
        picture.rgba,
    )
    return dict(
        input=picture.digest,
        hide=hide,
        actions=[asdict(s) for s in first.steps],
        stop=first.result.stop,
        output=stream.fingerprint,
        returned=ok,
        only=ok and len(stream) == 1,
        ended=first.result.stop == "eos",
    )


@torch.inference_mode()
def main(policy, results):
    if RESULT.exists() or ARCHIVE.exists() or policy != sha(PLAN) or results != sha(SCORES):
        raise ValueError("Expected an unopened comparison")
    z = read(SCORES)
    if not z["eligible"] or z["lone"]:
        raise ValueError("Changed registration")
    t = time.perf_counter()
    root = cpu()
    _, images, _ = load(PANEL)
    app, card = Model.load(DEPLOY, expected=MODEL, device="cpu", with_shelf=False)
    try:
        old = Writer.attach(app, card, MIXED)
        new = AffinityWriter.attach(app, card, MIXED)
        examples = [audit(app, old, new, p, False) for p in images[:32]]
        blank = audit(app, old, new, images[0], True)
    finally:
        app.close()
    ledger = save_rows(ARCHIVE, examples + [blank])
    write(
        RESULT,
        dict(
            policy=policy,
            scores=results,
            model=MODEL,
            writer=MIXED,
            sources=PANEL,
            source=sha(__file__),
            question=ASK,
            ledger=ledger,
            n=len(examples),
            matched=len(examples),
            hidden_matched=True,
            brief={k: sum(x[k] for x in examples) for k in ("returned", "only", "ended")},
            cost=receipt(root, t),
        ),
    )
    print("verified", sha(RESULT), read(RESULT)["brief"])


if __name__ == "__main__":
    main(*sys.argv[1:])
