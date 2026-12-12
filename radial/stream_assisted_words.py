"""Give the visual partner one temporary output word per supplied picture.

Return the original colour/alpha at the moment of generation and an optional
text projection. Use an Offset to perturb an occurrence before choosing an
image. Dropping the attachment restores the original text model unchanged.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

from .stream_atlas import Reader as Strokes, normalize, luminance
from .stream_book_camera import Plate
from .stream_engine import HERE
from .stream_exchange import loads
from .stream_folio import Folio, Glyph
from .stream_foreign import Reader
from .stream_foreign_decode import Request, Decoder
from .stream_foreign_vision import observe
from .stream_foreign_words import FIRST, bind, output
from .stream_local_words import prepare
from .stream_mixed_writer import Answer, Step, raster, plate_source, OPTICS, AGENT
from .stream_open_model import history_rows
from .stream_shelf import file_hash
from .stream_tape import Joint
from .stream_unified import Model

CARD = "evidence/stream-v1/local-vocabulary"
PARAMETERS = ".local/stream-v1/local-vocabulary/direct.safetensors"


class Generated(Answer):
    def receipt(self, *, full=False):
        data = super().receipt(full=full)
        data["generator"] = "EquiSymbol picture words with Qwen3-VL-2B-Instruct"
        for k, row in enumerate(data["images"]):
            row["id"] = FIRST + k
        return data


class Trace:
    """Check the lexical and image scores through the actual visual field."""

    def __init__(self, partner, images, notify=None):
        self.partner = partner
        self.images = images
        self.notify = notify
        self.steps = []

    def observe(self, t, keys, scores, picked, logp):
        if t != len(self.steps) or scores.field is None or picked.numel() != 1:
            raise RuntimeError("expected one mixed answer")
        word = int(picked.item())
        with torch.autocast(picked.device.type, enabled=False):
            v = scores.field[0]
            points = v @ keys.basis.T
            if not torch.allclose(points, scores.slots[0], atol=1e-4, rtol=1e-4):
                raise ArithmeticError("changed output field")
            local = points.softmax(-1)
            gate = scores.gate[0].sigmoid()
            if word >= FIRST:
                p = gate * local[scores.objects[0] == word - FIRST].sum()
            else:
                p = (-scores.gate[0]).sigmoid() * scores.logits[0].softmax(0)[word]
            if not torch.isclose(logp[0].exp(), p, atol=1e-6, rtol=2e-4):
                raise ArithmeticError("changed output probability")
        self.steps.append(
            Step(t, word, float(logp.item()), float(gate), tuple(v.tolist()), tuple(local.tolist()))
        )

    def echo(self, t, chosen, ended):
        step = self.steps[t]
        if ended.item() or step.action != int(chosen.item()):
            raise ValueError("post-stop action")
        (word,), _ = self.partner.code.pass_through([step.action])
        cell = None
        if word >= FIRST:
            cell = self.images.cells[word - FIRST]
            readback, _ = self.partner.transfer(Folio((cell,)))
            if len(readback.objects) != 1 or raster(cell) != raster(readback.cells.cells[0]):
                raise RuntimeError("changed intermediate drawing")
        if self.notify is not None:
            self.notify(step, cell)
        return chosen.new_tensor([word])


def lookup(joint, value, question, other, history):
    e = prepare(joint, value, question)
    b = bind(other.alphabet.encode, e.message, history=history_rows(history))
    if b.objects != tuple(range(len(e.images))) or b.target:
        raise RuntimeError("nonlocal input")
    return e, b


class Writer:
    def __init__(self, agent, strokes, reader):
        p = agent.partner
        if p is None or p.basis != "direct" or reader.handles:
            raise ValueError("attach a frozen direct-base partner and a picture-word adapter")
        self.joint = agent.joint
        self.channel = Joint(p.channel.alphabet)
        if self.channel.start != FIRST:
            raise ValueError("unexpected partner alphabet")
        self.vision = p.net.model.visual
        self.decoder = Decoder(p.net.model.language_model, reader)
        self.guard = agent.guard
        self.stroke = strokes
        if reader.dim != reader.width + strokes.views * strokes.model.output:
            raise ValueError("mismatched stroke vectors")

    @classmethod
    def attach(cls, agent, expected, *, root=HERE):
        root = Path(root)
        directory = root / CARD
        summary = directory / "direct.json"
        if not expected or file_hash(summary) != expected:
            raise ValueError("unexpected fitted picture-word release")
        rec = json.loads(summary.read_bytes())
        if rec["arm"] != "direct" or file_hash(directory / "observations.json") != rec["observations"]:
            raise ValueError("unexpected visual observations")
        if agent.partner is None or agent.partner.basis != "direct":
            raise ValueError("enable the frozen partner")
        p = agent.partner
        if rec["base"]["total"] != p.model_parameters or rec["base"]["visual"] != p.visual_parameters:
            raise ValueError("wrong pretrained model")
        bank = json.loads((directory / "observations.json").read_bytes())
        path = root / PARAMETERS
        if file_hash(path) != rec["weights"] or rec["base"]["width"] != bank["width"]:
            raise ValueError("incorrect extension weights")
        for item, h in rec["bindings"].items():
            if item.startswith("radial/") and file_hash(root / item) != h:
                raise ValueError("mismatched runtime")
        with agent.guard:
            device = p.device
            strokes = Strokes.load(root / OPTICS, expected=bank["manifest"], device=device)
            reader = Reader(p.net.model.language_model.config, bank["width"])
            if reader.learned != rec["parameters"]:
                raise ValueError("parameter count")
            reader.load_state_dict(load_file(str(path)), strict=True)
            return cls(agent, strokes, reader.eval().requires_grad_(False).to(device))

    @torch.inference_mode()
    def __call__(
        self,
        value,
        question=None,
        *,
        limit=64,
        history=(),
        edit=None,
        hide=False,
        noid=False,
        notify=None,
    ):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 512:
            raise ValueError("use 1 to 512 actions")
        with self.guard:
            envelope, prompt = lookup(self.joint, value, question, self.channel, history)
            cells = envelope.images
            raw = np.stack([normalize(luminance(g)) for g in cells.cells])
            vector = observe(self.vision, self.stroke, torch.from_numpy(raw).to(self.decoder.device))
            req = Request.batch([prompt], vector, self.decoder.device)
            trace = Trace(self.channel, cells, notify)
            (words,) = self.decoder.generate(
                req,
                limit=limit,
                hide=hide,
                noid=noid,
                field=True,
                observe=trace.observe,
                edit=edit,
                wire=trace.echo,
            )
            if tuple(s.action for s in trace.steps) != words:
                raise RuntimeError("inconsistent emitted words")
            final = output(self.channel, self.joint, cells, words)
            positions = tuple(i for i, w in enumerate(prompt.prompt) if w >= FIRST)
            return Generated(
                final,
                cells,
                prompt.prompt,
                positions,
                tuple(trace.steps),
                envelope.inputs,
                tuple(map(bool, raw.max((1, 2)))),
                hide,
                edit is not None,
            )

    def answer(self, q, *, override=None, **kw):
        page = q.seen.folio
        if isinstance(q.seen, Plate):
            page = plate_source(q.seen, self.joint.alphabet.spelling, override)
        elif override is not None:
            raise ValueError("use the edited surface directly")
        return self(page, None if q.question is None else q.question.folio, history=q.history, **kw)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--ask")
    p.add_argument(
        "--cell", action="store_true", help="treat the entire input image as an unencoded shape"
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--adapter", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    agent, _ = Model.load(
        HERE / AGENT,
        expected=args.base,
        device="cpu",
        books=True,
        with_shelf=False,
        partner={"device": args.device},
    )
    try:
        writer = Writer.attach(agent, args.adapter)
        if args.cell:
            from PIL import Image
            from .stream_folio import size_ok

            with Image.open(args.source) as im:
                if not size_ok(*im.size):
                    raise ValueError("excessive dimensions")
                x = Folio((Glyph.from_image(im),))
        elif args.source.suffix.lower() == ".eqg":
            x = loads(args.source.read_bytes(), agent.joint)
        else:
            x = args.source.read_bytes()
        q = agent.see(x, args.ask)
        a = writer.answer(q, limit=args.limit)
        a.write(args.out, agent.joint)
        print(
            json.dumps(
                dict(
                    reading=a.projection,
                    generated_drawings=len(a.result.addresses),
                    stop=a.result.stop,
                    valid_text=a.result.valid_utf8,
                    surface=a.visual.fingerprint,
                ),
                ensure_ascii=False,
            )
        )
    finally:
        agent.close()


if __name__ == "__main__":
    cli()
