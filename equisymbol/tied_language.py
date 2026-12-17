"""One visual writing engine, without a selector, second encoder stack or task router."""

from __future__ import annotations
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load, save
import torch
from torch import nn

from radial.ilm import checkpoint
from radial.stream_page_fill import Interpreter
from radial.stream_visual_encoder import Names
from . import tied_writing as core
from .context_reader import camera
from .pipeline import Response
from .scene import Scene
from .vision import VisualInput
from .visual_features import FeatureReader

PARENT = "103c8c116d06dc40b4c26dfbd4a5c0234b45097d59cc239e893fb04f1da4b811"
LINE = "775e94b307d4267b1d217b0878a22687fb3cf7296993b1a1bd391f81b2ee970a"
MEASURED = "f14006294251b039424ecaf169d27338a7ca29775c584532f2271c4f3ef7a664"
OPTICS = "f11f43e9b53a81b4da1fb8e742426496ea3d67bfa27f30373d32a5f72e589d20"
TOTAL = 21132480
SIZE = dict(
    eye=908352, writing=core.PEN_SIZE, camera_projection=132480, spelling=460117, line_camera=671813
)


class Perception(nn.Module):
    """The only parts needed from the earlier reader are two local projections."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.optical = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 128), nn.LayerNorm(128)
        )
        self.names = Names()


def _checked(vision, state):
    reference = vision.state_dict()
    if state.keys() != reference.keys():
        raise ValueError("Require only the optical projection and readout")
    for key, w in state.items():
        if (
            w.dtype != reference[key].dtype
            or w.shape != reference[key].shape
            or not torch.isfinite(w).all()
        ):
            raise ValueError("Unexpected visual weight " + key)
    vision.load_state_dict(state, strict=True)


def extract(parent):
    """One-time conversion of a pinned reader checkpoint. No examples are needed."""
    blob = Path(parent).read_bytes()
    if sha256(blob).hexdigest() != PARENT:
        raise ValueError("Changed reader")
    weights = {k: v for k, v in load(blob).items() if k.startswith(("encoder.optical.", "names."))}
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        _checked(Perception(), weights)
    return save(weights, metadata=dict(reader=PARENT))


class _Writer(checkpoint.CheckpointPen):
    def __init__(self, net, digest, eye, outs, pin):
        self.mode = "tied"
        self.reader = Interpreter(outs, weights=pin)
        self.device = self.reader.device
        self.parameters = core.PEN_SIZE
        self.digest = digest
        self.writer = checkpoint.redraw.native.Writer(eye, net)

    @property
    def readout(self):
        return self.reader


class TiedWriting:
    """Open text, token pieces, an image, a glyph or a stream and return committed ink.

    Pages and questions use the mark order supplied by the caller or recovered by
    the line camera. Call prepare to edit or combine views before writing.
    """

    @classmethod
    def load(
        cls,
        writer,
        writer_sha256,
        perception,
        perception_sha256,
        lines,
        *,
        device="cpu",
        optical_table=None,
    ):
        state = Path(perception).read_bytes()
        if not sha256(state).hexdigest() == perception_sha256 == OPTICS:
            raise ValueError("Changed visual projections")
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            lens = Perception()
            _checked(lens, load(state))
            lens = lens.eval().requires_grad_(False).to(device)
            eye = camera(device=device)
            view = SimpleNamespace(eye=eye, layer=lens, fit=PARENT, device=next(eye.parameters()).device)
            if optical_table is None:
                line = FeatureReader.load(view, Path(lines), LINE)
            else:
                # This file reproduces measurements by the same CPU optical model.
                # It is never used by the GPU evaluation.
                if torch.device(device).type != "cpu":
                    raise ValueError("Cached observations were verified on CPU")
                from .visual_cache import Table, references

                master = Table.restore(references(), Path(optical_table).read_bytes(), MEASURED)
                line = master.camera(view, lines, LINE).eye
            if line.learning != "joint":
                raise ValueError("Use the joint camera")
            bank = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
            body = core.restore(Path(writer).read_bytes(), writer_sha256, bank, device=device)
        model = cls.__new__(cls)
        model.optical = lens.encoder.optical
        model.device = device
        model.eye = eye
        model.lines = line
        model.optical_table = MEASURED if optical_table is not None else None
        model.layer = VisualInput(device=device, weights=(Path(lines), LINE), reader=line, match=False)
        model.writer = _Writer(body, writer_sha256, eye, lens.names, perception_sha256)
        model.inventory()
        return model

    def inventory(self):
        pen = self.writer.writer
        core.check(pen.model)
        modules = dict(
            eye=self.eye,
            writing=pen.model,
            camera_projection=self.optical,
            spelling=self.writer.reader.net,
            line_camera=self.lines.net,
        )
        seen = set()
        counts = {}
        sizes = 0
        for name, mod in modules.items():
            counts[name] = 0
            if mod.training:
                raise ValueError("Use terminal weights")
            for p in mod.parameters():
                storage = p.untyped_storage()
                if (
                    p.requires_grad
                    or storage.data_ptr() in seen
                    or p.numel() * p.element_size() != storage.nbytes()
                ):
                    raise ValueError("Duplicated, sliced or trainable serving weights")
                seen.add(storage.data_ptr())
                sizes += storage.nbytes()
                counts[name] += p.numel()
        if counts != SIZE or sum(counts.values()) != TOTAL or pen.camera is not self.eye:
            raise ValueError("Changed installation")
        return dict(
            **counts,
            total=TOTAL,
            writer_weights=self.writer.digest,
            camera_mode=self.lines.learning,
            perception=self.writer.reader.weights,
            camera_file=self.lines.pin,
            projection_source=PARENT,
            locked=True,
            learned_bytes=sizes,
            visual_cache=self.lines.space.memory(),
            palette=checkpoint.BANK,
            optical_table=self.optical_table,
            palette_bytes=pen.model.paint.bank.numel(),
        )

    def prepare(self, *parts):
        if len(parts) == 1 and isinstance(parts[0], Scene):
            return parts[0]
        return self.layer.prepare(*parts)

    @torch.inference_mode()
    def __call__(self, *parts, source=None, maximum=192, pictures_only=False, cache=True, history=None):
        q = self.prepare(*parts)
        p = None if source is None else self.prepare(source)
        if len(q) + (4 if p is None else 6 + len(p)) > 4096:
            raise ValueError(
                "Supply the complete request in at most 4096 positions including control marks"
            )
        if not isinstance(pictures_only, bool) or not isinstance(cache, bool):
            raise TypeError("Use boolean options")
        prior = {}
        if history is not None:
            from .continuation import History

            if not isinstance(history, History) or len(history.events) + maximum > 2048:
                raise ValueError("Prefix and maximum must fit the causal memory")
            if history.events:
                prior = dict(prefix=history.visual, boundaries=history.boundaries)
        reply = self.writer.write(
            q.working.visual,
            None if p is None else p.working.visual,
            maximum=maximum,
            project=not pictures_only,
            cache=cache,
            **prior,
        )
        reply = replace(reply, trace=dict(reply.trace, renderer="tied", line_camera=self.lines.pin))
        return Response(q, p, reply)

    def write(self, question, source=None, **kwargs):
        return self(question, source=source, **kwargs)
