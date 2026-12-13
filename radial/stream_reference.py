"""Ask an illustrated reference question and export the model's visual answer.

The returned title, original page, raw text projection and estimated reading
are separate. This interface never inserts a lookup key or a missing picture.
"""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import argparse
import json
import time
import cv2
import torch

from .stream_codec import V
from .stream_folio import Folio, png
from .stream_illustrated_writer import Illustrator
from .stream_exchange import dumps, loads
from .stream_unified import Model, HERE

CARD = HERE / "evidence/stream-v1/assistant/model.json"
BASE = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"


def report(response, *, detail=False):
    """Pair each visual position with all of its source addresses.

    Text may itself contain U+FFFC. Decide which steps were images from the
    generated actions. An occurrence is a position, not the winning class.
    """
    turn = response.answer
    bank = turn.bank.cells
    if any(
        not 0 <= p < len(turn.prompt) or not V <= turn.prompt[p] < V + len(bank) for p in turn.positions
    ) or list(turn.positions) != [i for i, w in enumerate(turn.prompt) if w >= V]:
        raise ValueError("Invalid occurrence address")
    # The immutable page must attest to the *order* of occurrences. Rebuilding
    # the list from the prompt twice would miss a silently changed pointer.
    requested = [bank[turn.prompt[p] - V].digest for p in turn.positions]
    inventory = {c.digest for c in bank}

    def visible(folio):
        return [c.digest for c in folio.cells if c.digest in inventory]

    if requested != (visible(turn.source) if turn.source is not None else []):
        raise ValueError("Drawing identity changed between the page and the prompt")
    trace = response.trace(full=detail)
    keys = trace["illustrations"]
    if len(keys) != len(turn.positions):
        raise ValueError("Unmatched drawing")
    images = []
    for i, g in enumerate(bank):
        positions = [j for j, p in enumerate(turn.positions) if turn.prompt[p] == V + i]
        if not positions or any(g.digest != keys[j]["image"] for j in positions):
            raise ValueError("Drawing identity changed")
        images.append(dict(id=V + i, sha=g.digest, size=[g.width, g.height], references=positions))
    out = []
    for step in turn.steps:
        if step.action >= V:
            k = step.action - V
            if not 0 <= k < len(images):
                raise ValueError("Invalid picture address")
            out.append(dict(step=step.index, **images[k]))
    if (
        tuple(s.action for s in turn.steps) != turn.result.actions
        or [s["id"] - V for s in out] != list(turn.result.addresses)
        or [s["sha"] for s in out] != visible(turn.result.visual)
    ):
        raise ValueError("Drawing identity changed between model and output")
    trace.update(
        generator="EquiSymbol · " + response.arm,
        valid_utf8=turn.result.valid_utf8,
        images=images,
        selections=out,
        occurrences=turn.positions,
        prompt=turn.prompt,
    )
    if detail:
        trace["steps"] = trace["answer"].pop("steps")
    return trace


def save(directory, model, q, response, *, state):
    """Write exact streams, legible previews, and a checksum ledger. Never overwrite a prior record."""
    root = Path(directory)
    root.mkdir(mode=0o700, exist_ok=False, parents=True)
    hashes = {}
    record = report(response, detail=True)

    def put(name, data):
        if name in hashes:
            raise ValueError("File collision")
        (root / name).write_bytes(data)
        hashes[name] = sha256(data).hexdigest()

    def emit(prefix, folio):
        file = prefix + ".eqg"
        put(file, dumps(model.joint.encode(folio)))
        back = model.joint.read(loads((root / file).read_bytes(), model.joint)).cells
        if back.fingerprint != folio.fingerprint:
            raise ValueError("Stream export mismatch")
        pages = []
        for i, data in enumerate(folio.pages(), 1):
            name = prefix + f"-{i:03}.png"
            put(name, data)
            pages.append(name)
        if len(folio):
            reconstructed = Folio.join(((root / name).read_bytes() for name in pages))
            if reconstructed.fingerprint != folio.fingerprint:
                raise ValueError("Page export mismatch")
            if len(folio) <= 2048:
                put(prefix + "-preview.png", png(folio.canvas(columns=16, side=64)))
        return dict(stream=file, pages=pages, cells=len(folio), fingerprint=folio.fingerprint)

    folios = dict(
        input=emit("input", q.seen.folio),
        title=emit("title", response.visit.title.result.visual),
        answer=emit("answer", response.visual),
    )
    if q.question is not None:
        folios["question"] = emit("question", q.question.folio)
    if response.answer.source is not None:
        folios["reference"] = emit("reference", response.answer.source)
    for i, a in enumerate(record["selections"], 1):
        cell = response.answer.bank.cells[a["id"] - V]
        put(f"drawing-{i:03}.png", png(cell.original()))
    result = dict(
        state=state,
        response=response.answer.result.raw,
        reading=response.projection,
        stop=response.answer.result.stop,
        camera=q.seen.view.text,
        streams=folios,
        trace=record,
        files=hashes,
    )
    (root / "record.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return result


def input_file(path, model):
    if path.stat().st_size > 160 * 1024**2:
        raise ValueError("File too large")
    data = path.read_bytes()
    return loads(data, model.joint) if path.suffix.lower() == ".eqg" else data


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Enter the entire question, or ask about a separate input")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path, help="Original image, a lossless PNG frame or .eqg")
    source.add_argument("--text", help="Text supplied alongside the question")
    parser.add_argument(
        "--choice", required=True, help="SHA-256 of the externally selected development choice"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    if not args.question.strip() or (args.text is not None and not args.text.strip()):
        parser.error("An input cannot be empty")
    start = time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    agent, card = Model.load(CARD, device=args.device, expected=BASE)
    try:
        writer = Illustrator.attach(agent, card, args.choice)
        ready = time.monotonic()
        value = input_file(args.file, agent) if args.file else args.text
        q = agent.see(args.question) if value is None else agent.see(value, args.question)
        read = time.monotonic()
        answer = writer.answer(q)
        if args.device == "cuda":
            torch.cuda.synchronize()
        end = time.monotonic()
        record = save(
            args.out,
            agent,
            q,
            answer,
            state=dict(
                base=BASE,
                choice=args.choice,
                device=args.device,
                load=ready - start,
                capture=read - ready,
                generation=end - read,
            ),
        )
        trace = record["trace"]
        print(
            json.dumps(
                dict(
                    camera=record["camera"],
                    title=trace["head"],
                    entry=trace["key"],
                    generated=record["response"],
                    stop=record["stop"],
                    pictures=len(trace["selections"]),
                    output=str(args.out / "record.json"),
                ),
                ensure_ascii=False,
            )
        )
    finally:
        agent.close()


if __name__ == "__main__":
    cli()
