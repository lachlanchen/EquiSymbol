"""Give the visual pen one contextual state per observed mark.

The host reader owns the encoder. This file stores a continuation of the pen
and a linear map, never another copy of the encoder. Training through the map
cannot update the reader or the camera.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load, save

from radial.ilm import small_pen, checkpoint
from radial.stream_page_fill import Interpreter
from . import context_reader as reading
from .visual_language import VisualLanguage, VisualInput, _IntegratedPen

MODES = ("shape", "context")
WIDTH = 256
ADDED = WIDTH * WIDTH
PEN_SIZE = small_pen.PARAMETERS + ADDED
VERSION = "equisymbol/context-writing/1"


@dataclass(frozen=True)
class Request:
    """A non-owning route into the same immutable encoder used for reading."""

    encoder: reading.Recurrent
    mode: str
    digest: str

    def __post_init__(self):
        if self.mode not in MODES or not isinstance(self.encoder, reading.Recurrent):
            raise ValueError("Choose shape or context and supply the recurrent reader")
        if self.encoder.training or any(p.requires_grad for p in self.encoder.parameters()):
            raise ValueError("Require the frozen visual encoder")
        if (
            not isinstance(self.digest, str)
            or len(self.digest) != 64
            or any(c not in "0123456789abcdef" for c in self.digest)
        ):
            raise ValueError("Use the reader's full SHA-256")

    def __deepcopy__(self, memo):
        # Optional pen training can duplicate the writer. The shared features stay frozen.
        return self

    @torch.no_grad()
    def __call__(self, x, tags, valid):
        net = self.encoder
        if net.training or next(net.parameters()).device != x.device:
            raise ValueError("Require one frozen reader on the writer's device")
        if self.mode == "shape":
            return net.out(net.skip(net.images(x, tags)))
        return net(x, tags, attend=valid)

    def metadata(self):
        return {"schema": VERSION, "reader": self.digest, "view": self.mode}


class Page(nn.Module):
    def __init__(self, small, request):
        super().__init__()
        self.local = small
        self.cfg = small.cfg
        self.request = request
        if self.cfg != small_pen.SETTINGS.page or self.cfg.restore != WIDTH:
            raise ValueError("Expected the compact visual pen")
        ref = next(small.parameters())
        self.bridge = nn.Linear(WIDTH, WIDTH, bias=False, device=ref.device, dtype=ref.dtype)
        nn.init.zeros_(self.bridge.weight)

    def forward(self, glyphs, roles, *, features=None, attend=None):
        place = self.local(glyphs, roles, features=features, attend=attend)
        state = self.request(glyphs, roles, attend)
        residual = self.bridge(state)
        if attend is not None:
            residual = residual.masked_fill(~attend[..., None], 0.0)
        return place + residual.to(place.dtype)


def bind(net, reader, mode):
    """In-place initialization on a new compact pen. The reader is unmodified."""
    if net.cfg != small_pen.SETTINGS or isinstance(net.page, Page):
        raise ValueError("Require an original compact writer")
    if reader.arm != "shared":
        raise ValueError("Require the terminal Shared context")
    req = Request(reader.layer.encoder, mode, reader.fit)
    if next(net.parameters()).device != next(req.encoder.parameters()).device:
        raise ValueError("Place the reader and pen on the same device")
    net.page = Page(net.page, req)
    if sum(p.numel() for p in net.parameters()) != PEN_SIZE:
        raise ValueError("Unexpected writer inventory")
    return net


def pack(net):
    if not isinstance(net.page, Page) or net.cfg != small_pen.SETTINGS:
        raise TypeError("Require a connected visual writer")
    return save(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
        metadata=net.page.request.metadata(),
    )


def restore(blob, digest, reader, mode, bank):
    """Verify the source pairing before loading a single checkpoint."""
    if not isinstance(blob, bytes) or not digest or sha256(blob).hexdigest() != digest:
        raise ValueError("Unauthenticated writing checkpoint")
    req = Request(reader.layer.encoder, mode, reader.fit)
    size = int.from_bytes(blob[:8], "little")
    if size <= 0 or size > min(len(blob) - 8, 1024**2):
        raise ValueError("Invalid checkpoint header")
    if json.loads(blob[8 : 8 + size]).get("__metadata__") != req.metadata():
        raise ValueError("Mismatched reader or mode")
    weights = load(blob)
    device = next(req.encoder.parameters()).device
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        net = bind(small_pen.new_writer(bank).to(device), reader, mode)
        wanted = net.state_dict()
        if weights.keys() != wanted.keys():
            raise ValueError("Incomplete writer state")
        for k, x in weights.items():
            if x.shape != wanted[k].shape or x.dtype != wanted[k].dtype or not torch.isfinite(x).all():
                raise ValueError("Unexpected shape, precision or value for " + k)
        net.load_state_dict(weights, strict=True)
        return net.eval().requires_grad_(False)


class _ReaderPen(_IntegratedPen):
    def __init__(self, path, digest, context, mode, device):
        self.mode, self.device, self.digest = "small", device, digest
        self.projection = None
        bank = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
        net = restore(Path(path).read_bytes(), digest, context, mode, bank)
        self.parameters = PEN_SIZE
        self.reader = Interpreter(context.layer.names, weights=context.fit)
        self.writer = checkpoint.redraw.native.Writer(context.eye, net)


class ContextWriting(VisualLanguage):
    """Shared-context pen with the same input, question, correction and output API."""

    @classmethod
    def load(
        cls, reader_weights, reader_sha256, writer_weights, writer_sha256, *, arm="context", device="cpu"
    ):
        observer = reading.Reader.load(
            reader_weights, arm="shared", checksum=reader_sha256, device=device
        )
        pen = _ReaderPen(writer_weights, writer_sha256, observer, arm, device)
        return cls(observer, pen, VisualInput(device=device, match=False), device)

    @classmethod
    def pretrained(cls, **options):
        raise ValueError("Supply both independently authenticated checkpoints to ContextWriting.load")

    def inventory(self):
        from .visual_features import FeatureReader, PARAMETERS as CAMERA

        eye = self.context.eye
        ink = self.writer.writer.model
        req = ink.page.request
        if not (
            eye is self.writer.writer.camera
            and self.writer.readout.net is self.context.layer.names
            and req.encoder is self.context.layer.encoder
            and req.digest == self.context.fit
        ):
            raise ValueError("Not all parts of the visual state are shared")
        if self.context.arm != "shared":
            raise ValueError("Wrong reader")
        image = self.layer.eye
        features = isinstance(image, FeatureReader)
        if features and image.context != self.context.fit:
            raise ValueError("Camera targets came from another reader")
        paths = dict(eye=eye, trunk_and_heads=self.context.layer, writer=ink, line_camera=image.net)
        params = {}
        buffers = {}
        counts = {}
        for k, module in paths.items():
            if module.training:
                raise ValueError("Require a frozen model")
            counts[k] = 0
            for p in module.parameters():
                ptr = p.untyped_storage().data_ptr()
                if ptr in params:
                    raise ValueError("Overlapping storage between counted parts")
                params[ptr] = p
                counts[k] += p.numel()
            for buf in module.buffers():
                if buf.numel():
                    ptr = buf.untyped_storage().data_ptr()
                    buffers[ptr] = buf.untyped_storage().nbytes()
        if counts != dict(
            eye=reading.EYE,
            trunk_and_heads=reading.PARAMETERS - reading.EYE,
            writer=PEN_SIZE,
            line_camera=CAMERA if features else 247220,
        ):
            raise ValueError("Unexpected sizes")
        return dict(
            **counts,
            total=sum(counts.values()),
            bridge=ADDED,
            learned_bytes=sum(t.numel() * t.element_size() for t in params.values()),
            buffer_storage_bytes=sum(buffers.values()),
            reader_weights=self.context.fit,
            writer_weights=self.writer.digest,
            camera_file=self.layer.weights[1],
            optical_table=getattr(getattr(self.context, "fixed", None), "signature", None),
            camera_mode=image.learning if features else "local",
            visual_cache=image.space.memory() if features else None,
            palette=checkpoint.BANK,
            arm=self.context.arm,
            writer_view=req.mode,
            shared_spelling=sum(p.numel() for p in self.writer.readout.net.parameters()),
            locked=not any(p.requires_grad for p in params.values()),
        )
