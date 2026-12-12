"""A temporary output alphabet attached to the existing compact assistant.

Illustrations are actions of the autoregressive model. Each selected picture
returns to its next input position as the very same drawing. A public field
edit acts on the relative probabilities of pictures, never on emitted text.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import threading

import cv2
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from .stream_atlas import Reader, measure
from .stream_book_camera import Plate
from .stream_codec import V
from .stream_engine import HERE
from .stream_exchange import dumps, loads
from .stream_folio import Folio, png
from .stream_interleaved import Adapter
from .stream_local_words import prepare, realize, Realization
from .stream_mix_decode import Decoder, Prompt
from .stream_shelf import file_hash
from .stream_unified import Model

ADAPTER = "evidence/stream-v1/interleaved/visual.json"
OPTICS = ".local/stream-v1/atlas/reader/model.json"
AGENT = "evidence/stream-v1/assistant/model.json"


def raster(g):
    return g.width, g.height, g.rgba


@dataclass(frozen=True)
class Offset:
    """Add log weight at a source occurrence, before aliases are pooled.

    Both the output step and source occurrence use zero-based numbering.
    """

    occurrence: int
    nats: float
    step: int | None = None

    def __post_init__(self):
        for v in [self.occurrence] if self.step is None else [self.occurrence, self.step]:
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError("Expected nonnegative occurrence and step")
        if type(self.nats) not in (int, float) or not math.isfinite(self.nats) or abs(self.nats) > 64:
            raise ValueError("Use a finite change of at most 64 nats")

    def __call__(self, t, keys, field):
        if self.occurrence >= keys.basis.size(0):
            raise ValueError("Occurrence exceeds the input length")
        if self.step is None or t == self.step:
            return field + self.nats * keys.basis[self.occurrence]
        return field


@dataclass(frozen=True)
class Step:
    index: int
    action: int
    logp: float
    probability_image: float
    field: tuple[float, ...]
    conditional: tuple[float, ...]


@dataclass(frozen=True)
class Answer:
    result: Realization
    source: Folio
    prompt: tuple[int, ...]
    occurrences: tuple[int, ...]
    steps: tuple[Step, ...]
    inputs: tuple[dict, ...]
    ink: tuple[bool, ...]
    hidden: bool
    edited: bool

    @property
    def visual(self):
        return self.result.visual

    @property
    def projection(self):
        return self.result.projection

    def receipt(self, *, full=False):
        return dict(
            generator="EquiSymbol mixed",
            inputs=self.inputs,
            source=self.source.fingerprint,
            images=[
                dict(id=V + i, sha=c.digest, size=[c.width, c.height], ink=self.ink[i])
                for i, c in enumerate(self.source.cells)
            ],
            prompt=self.prompt,
            occurrences=self.occurrences,
            hidden=self.hidden,
            edited=self.edited,
            output=self.result.receipt(),
            steps=[
                vars(s)
                if full
                else dict(
                    index=s.index, action=s.action, logp=s.logp, probability_image=s.probability_image
                )
                for s in self.steps
            ],
        )

    def write(self, directory, joint):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=False)
        record = self.receipt(full=True)
        record.update(raw=self.result.raw, text=self.projection)
        paths = {}

        def put(k, b):
            (d / k).write_bytes(b)
            paths[k] = hashlib.sha256(b).hexdigest()

        packet = dumps(joint.encode(self.visual))
        cells = joint.read(loads(packet, joint)).cells
        if cells.fingerprint != self.visual.fingerprint:
            raise ValueError("Reopened transport differs from returned ink")
        put("answer.eqg", packet)
        if cells:
            for i, b in enumerate(cells.pages()):
                put(f"stream-{i:03}.png", b)
        for i, k in enumerate(self.result.addresses):
            put(f"drawing-{i:03}.png", png(self.source.cells[k].original()))
        (d / "trace.json").write_text(
            json.dumps(dict(record, files=paths), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )


class Replay:
    """Check the field, routed visual masses, action code and feedback raster."""

    def __init__(self, joint, images, notify=None):
        self.joint = joint
        self.images = images
        self.notify = notify
        self.state = []

    def observe(self, t, keys, scores, picked, logp):
        if t != len(self.state) or scores.field is None or picked.numel() != 1:
            raise RuntimeError("Expected a single mixed response")
        v = scores.field[0]
        slots = v @ keys.basis.T
        p = slots.softmax(-1)
        gate = scores.gate[0].sigmoid()
        # Image and text draws compete globally after duplicate routing.
        chosen = int(picked.item())
        if chosen >= V:
            mix = p[scores.ids[0] == chosen - V].sum()
            probability = gate * mix
        else:
            probability = (-scores.gate[0]).sigmoid() * scores.words[0].softmax(0)[chosen]
        if not torch.isclose(probability, logp[0].exp(), atol=3e-7, rtol=2e-5):
            raise ArithmeticError("Output probability does not reproduce its field")
        s = Step(t, chosen, float(logp.item()), float(gate), tuple(v.tolist()), tuple(p.tolist()))
        self.state.append(s)

    def echo(self, t, chosen, ended):
        k = self.state[t].action
        if ended.item() or k != int(chosen.item()):
            raise RuntimeError("Unexpected action or past stop")
        address = self.joint.code.recover(self.joint.code.pack([k]))
        if address.ids != (k,) or any(any(a) for a in address.errors):
            raise RuntimeError("Damaged visual action")
        recovered = address.ids[0]
        if k < V:
            recovered = self.joint.alphabet.feedback(recovered)
            cell = None
        else:
            # Read back a picture from its actual output position. Its
            # descriptor is cached by this exact immutable raster.
            cell = self.images.cells[recovered - V]
            tape = self.joint.encode(Folio((cell,)))
            check = self.joint.read(tape)
            if len(check.objects) != 1 or raster(cell) != raster(check.cells.cells[0]):
                raise RuntimeError("Returned glyph is inconsistent with its input")
        if self.notify is not None:
            self.notify(self.state[t], cell)
        return chosen.new_tensor([recovered])


def checked_weights(net, path, expected):
    """Reject a different deployment even if every tensor shape agrees."""
    if file_hash(path) != expected:
        raise ValueError("Unverified language weights")
    with safe_open(str(path), framework="pt", device="cpu") as src:
        state = net.state_dict()
        if set(state) != {k for k in src.keys() if not k.startswith("address.")}:
            raise ValueError("Inconsistent language tensors")
        for k, v in state.items():
            raw = src.get_tensor(k)
            if v.dtype != raw.dtype or not torch.equal(v.detach().cpu(), raw):
                raise ValueError("Active backbone differs from the visual adapter's base")


def plate_source(plate, spelling, override=None):
    """Reconstruct a row from a *predicted* caption and its original pixels.

    No question or reference label is used here. The linked heading column
    is kept in observed order. An edit may replace the picture values.
    """
    plate.verify()
    raw = plate.folio if override is None else override
    if not isinstance(raw, Folio) or len(raw) != len(plate.folio) or not plate.group:
        raise ValueError("Expected the complete visual record of this plate")
    cells = []
    for j in plate.group:
        label = plate.labels[j] or ""
        prefix = ("\n" if cells else "") + label + "："
        cells.extend(spelling.render(prefix.encode()).cells)
        cells.append(raw.cells[j].anonymous())
    return Folio(tuple(cells))


class Writer:
    """Share a frozen native language model. No visual partner is required."""

    def __init__(self, joint, network, adapter, reader, guard=None):
        if reader.views * reader.model.output != adapter.drawing_dim or adapter.eyes is None:
            raise ValueError("Incompatible optical descriptor")
        if (
            next(network.parameters()).dtype != torch.float32
            or next(adapter.parameters()).dtype != torch.float32
        ):
            raise ValueError("Use the selected FP32 language model and FP32 image adapter")
        self.joint = joint
        self.reader = reader
        self.decoder = Decoder(network, adapter)
        self.guard = guard if guard is not None else threading.RLock()

    @classmethod
    def attach(cls, agent, card, expected, *, root=HERE):
        root = Path(root)
        path = root / ADAPTER
        if not expected or file_hash(path) != expected:
            raise ValueError("Expected the published image adapter digest")
        summary = json.loads(path.read_bytes())
        name = card["language"]["file"]
        if (
            summary["arm"] != "visual"
            or card["bindings"][name] != summary["base"]["weights"]
            or summary["base_head_active"]
            or agent.mode != "dialogue"
            or agent.basis != "direct"
        ):
            raise ValueError("Use the matching unquantized, direct-basis language model")
        with agent.guard:
            language = agent.model.language
            checked_weights(language, root / name, summary["base"]["weights"])
            device = next(language.parameters()).device
            path = (root / summary["file"]).resolve()
            if not path.is_relative_to(root.resolve()) or file_hash(path) != summary["weights"]:
                raise ValueError("Invalid image adapter")
            reader = Reader.load(
                root / OPTICS, expected=summary["descriptors"]["manifest"], device=device
            )
            adapter = Adapter(language.cfg, summary["drawing_dim"])
            if adapter.learned != summary["trainable"]:
                raise ValueError("Inconsistent visual adapter size")
            adapter.load_state_dict(load_file(str(path)), strict=True)
            return cls(
                agent.joint,
                language,
                adapter.eval().requires_grad_(False).to(device),
                reader,
                agent.guard,
            )

    @torch.inference_mode()
    def __call__(self, value, question=None, *, limit=48, hide=False, edit=None, notify=None):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
            raise ValueError("Use a positive limit up to 1024 actions")
        with self.guard:
            e = prepare(self.joint, value, question)
            bound = e.bind(self.joint)
            if len(bound.prompt) + limit - 1 > self.decoder.net.cfg.context:
                raise ValueError("Request leaves too little context for this answer budget")
            bank, marked = measure(self.reader.model, e.images, self.reader.views)
            prompt = Prompt.from_bound([bound], self.decoder.device, bank)
            recorder = Replay(self.joint, e.images, notify)
            (ids,) = self.decoder.generate(
                prompt,
                limit=limit,
                field=True,
                hide=hide,
                observe=recorder.observe,
                edit=edit,
                wire=recorder.echo,
            )
            if tuple(r.action for r in recorder.state) != ids:
                raise RuntimeError("Action log mismatch")
            realized = realize(self.joint, e.images, ids)
            return Answer(
                realized,
                e.images,
                bound.prompt,
                bound.positions,
                tuple(recorder.state),
                e.inputs,
                tuple(map(bool, marked)),
                hide,
                edit is not None,
            )

    def answer(self, q, *, override=None, **kwargs):
        if q.history:
            raise ValueError("Bind prior words and drawings explicitly in the input stream")
        source = q.seen.folio
        if isinstance(q.seen, Plate):
            source = plate_source(q.seen, self.joint.alphabet.spelling, override)
        elif override is not None:
            raise ValueError("Use an edited surface as the new source")
        return self(source, None if q.question is None else q.question.folio, **kwargs)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Photograph, framed PNG, or mixed .eqg")
    p.add_argument("--ask", help="An optional text question")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", required=True, help="Digest of the selected model.json")
    p.add_argument("--adapter", required=True, help="Digest of visual.json")
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    agent, card = Model.load(
        HERE / AGENT, expected=args.base, device=args.device, books=True, with_shelf=False
    )
    try:
        writer = Writer.attach(agent, card, args.adapter)
        data = args.source.read_bytes()
        if args.source.suffix.lower() == ".eqg":
            answer = writer(loads(data, agent.joint), args.ask, limit=args.limit)
        else:
            answer = writer.answer(agent.see(data, args.ask), limit=args.limit)
        answer.write(args.out, agent.joint)
        print(
            json.dumps(
                dict(
                    stop=answer.result.stop,
                    cells=len(answer.visual),
                    pictures=len(answer.result.addresses),
                    valid_text=answer.result.valid_utf8,
                    fingerprint=answer.visual.fingerprint,
                )
            )
        )
    finally:
        agent.close()


if __name__ == "__main__":
    cli()
