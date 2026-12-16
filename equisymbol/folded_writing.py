"""A writer that uses the reader's own trunk and eight independent causal histories.

The pen has no trainable character table. The field embeddings affect the image
path and the actions emit ink, addresses or structure. Only the separate,
optional spelling head can look at the completed pictures to return text.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load, save
import torch
from torch import nn

from radial.ilm import checkpoint, small_pen
from radial.stream_page_fill import Interpreter
from radial.stream_visible_reply import Configuration, Writer, Layer
from . import context_reader as reading
from .visual_language import VisualLanguage, VisualInput, _IntegratedPen

START = (2, 5)
RANK = 32
CFG = replace(Configuration(), hidden=512)
PEN_SIZE = 4_207_846
VERSION = "equisymbol/folded-writing/1"
MATRICES = ("qkv", "mix", "gate", "finish")
CROSS = ("query", "combine")


@dataclass(frozen=True)
class Source:
    """A non-owning use of one reader held by the full system."""

    encoder: reading.Recurrent
    digest: str

    def __post_init__(self):
        if (
            not isinstance(self.encoder, reading.Recurrent)
            or self.encoder.training
            or any(p.requires_grad for p in self.encoder.parameters())
        ):
            raise ValueError("Require the frozen contextual reader")
        if (
            not isinstance(self.digest, str)
            or len(self.digest) != 64
            or any(c not in "0123456789abcdef" for c in self.digest)
        ):
            raise ValueError("Require its SHA-256")

    def __deepcopy__(self, memo):
        return self

    def metadata(self):
        return {"schema": VERSION, "reader": self.digest}


class Residue(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, bias=False)
        self.down = nn.Linear(width, RANK, bias=False)
        self.up = nn.Linear(RANK, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(nn.functional.gelu(self.down(self.norm(x))))


class Paper(nn.Module):
    def __init__(self, request):
        super().__init__()
        self.request = request
        self.cfg = cfg = request.encoder.cfg
        self.adapters = nn.ModuleList(Residue(cfg.width) for _ in reading.STEPS)
        self.bridge = nn.Linear(cfg.restore, cfg.restore, bias=False)
        nn.init.eye_(self.bridge.weight)

    def forward(self, glyphs, roles, *, features=None, attend=None):
        # No detach here. Earlier adapters receive gradients through the fixed blocks.
        enc = self.request.encoder
        if enc.training or next(enc.parameters()).device != glyphs.device:
            raise ValueError("Restore the shared reader on the writing device")
        x = enc.images(glyphs, roles)
        if features is not None:
            if x.shape != features.shape:
                raise ValueError("Incompatible fields")
            x = x + features.to(x.dtype)
        b, t, _ = x.shape
        n = self.cfg.stride
        if t < 1 or t % n or t > n * self.cfg.groups:
            raise ValueError("Incomplete page")
        valid = None
        if attend is not None:
            if attend.shape != roles.shape or attend.dtype != torch.bool:
                raise ValueError("Require one boolean per glyph")
            valid = attend.reshape(b, -1, n).any(-1)[:, None, None, :]
        h = x.reshape(b, t // n, -1)
        cs = enc.angle[:, :, : h.size(1)]
        for adapt, j in zip(self.adapters, reading.STEPS, strict=True):
            h = adapt(enc.layers[j](h, cs, valid))
        features = enc.separate(enc.finish(h)).reshape(b, t, -1)
        return self.bridge(enc.out(features + enc.skip(x)))


class Occurrence(nn.Module):
    """Only the gains are new. Layers 0 and 1 own the matrices."""

    def __init__(self, source):
        super().__init__()
        self.heads = source.heads
        self.with_page = source.with_page
        self.norm = nn.LayerNorm(CFG.width, bias=False)
        self.norm2 = nn.LayerNorm(CFG.width, bias=False)
        if self.with_page:
            self.listen = nn.LayerNorm(CFG.width, bias=False)
        # Keep plain references to the modules, not views of parameter data.
        # The owner moves them on .to() and receives the sum of all gradients.
        for name in MATRICES + (CROSS if self.with_page else ()):
            object.__setattr__(self, name, getattr(source, name))

    forward = Layer.forward


def new(reader, bank):
    """Reader weights are deliberately excluded from the pen's state dictionary."""
    if reader.arm != "shared":
        raise ValueError("Require the pretrained Shared reader")
    page = Paper(Source(reader.layer.encoder, reader.fit))
    net = Writer(CFG, context=page, canvas=small_pen.model.glyph_law.Shared(bank))
    for i in range(2, CFG.depth):
        net.layers[i] = Occurrence(net.layers[i % 2])
    unique(net)
    return net


def unique(net):
    p = dict(net.named_parameters())
    if net.cfg != CFG or not isinstance(net.page, Paper) or len(net.layers) != 8:
        raise ValueError("Not a folded writer")
    if {k for k, _ in net.named_parameters(remove_duplicate=False)} != set(p):
        raise ValueError("Duplicate learned names")
    if sum(t.numel() for t in p.values()) != PEN_SIZE or len(
        {t.untyped_storage().data_ptr() for t in p.values()}
    ) != len(p):
        raise ValueError("Invalid writing inventory")
    if set(p) != set(net.state_dict()):
        raise ValueError("The trained state should contain each writer parameter once")
    for i, layer in enumerate(net.layers):
        if layer.with_page != (i % 2 == 0):
            raise ValueError("Incorrect page attention")
        for k in MATRICES + (CROSS if layer.with_page else ()):
            if getattr(layer, k) is not getattr(net.layers[i % 2], k):
                raise ValueError("Unfolded matrix")
    return len(p)


def channels(layer, n=CFG.hidden):
    """Indices minimizing the sum of omitted neuron bounds, in original order."""
    if not 0 < n <= layer.finish.weight.size(1):
        raise ValueError("Invalid selection size")
    a, b = layer.gate.weight.detach().cpu().double().chunk(2)
    c = layer.finish.weight.detach().cpu().double().T
    mass = a.norm(dim=1) * b.norm(dim=1) * c.norm(dim=1)
    if not torch.isfinite(mass).all():
        raise ValueError("Nonfinite channel")
    return mass.argsort(descending=True, stable=True)[:n].sort().values


@torch.no_grad()
def inherit(net, teacher):
    unique(net)
    if teacher.cfg != Configuration() or teacher.sizes()["total"] != 54_683_238:
        raise ValueError("Require the original Shared writer")
    for key, mod in net.named_children():
        if key not in ("page", "layers"):
            mod.load_state_dict(getattr(teacher, key).state_dict(), strict=True)
    for layer, parent in zip(net.layers, teacher.layers, strict=True):
        for key in ("norm", "norm2") + (("listen",) if layer.with_page else ()):
            getattr(layer, key).weight.copy_(getattr(parent, key).weight)
    keep = []
    for i, j in enumerate(START):
        layer, parent = net.layers[i], teacher.layers[j]
        for key in ("qkv", "mix") + (CROSS if layer.with_page else ()):
            getattr(layer, key).weight.copy_(getattr(parent, key).weight)
        sel = channels(parent)
        keep.append(sel.tolist())
        sel = sel.to(parent.gate.weight.device)
        layer.gate.weight.copy_(
            parent.gate.weight.index_select(0, torch.cat((sel, sel + teacher.cfg.hidden)))
        )
        layer.finish.weight.copy_(parent.finish.weight.index_select(1, sel))
    return keep


def pack(net):
    unique(net)
    return save(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
        metadata=net.page.request.metadata(),
    )


def restore(blob, digest, reader, bank):
    if not isinstance(blob, bytes) or sha256(blob).hexdigest() != digest:
        raise ValueError("Unauthenticated folded writer")
    req = Source(reader.layer.encoder, reader.fit)
    size = int.from_bytes(blob[:8], "little")
    if (
        size <= 0
        or size > min(len(blob) - 8, 1024**2)
        or json.loads(blob[8 : 8 + size]).get("__metadata__") != req.metadata()
    ):
        raise ValueError("Mismatched reader or architecture")
    weights = load(blob)
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        net = new(reader, bank)
        expected = net.state_dict()
        if weights.keys() != expected.keys():
            raise ValueError("Incomplete or duplicated pen")
        for k, t in weights.items():
            if (
                t.shape != expected[k].shape
                or t.dtype != expected[k].dtype
                or not torch.isfinite(t).all()
            ):
                raise ValueError("Invalid tensor " + k)
        net.load_state_dict(weights, strict=True)
        net = net.to(next(req.encoder.parameters()).device).eval().requires_grad_(False)
        unique(net)
        return net


class _Folded(_IntegratedPen):
    def __init__(self, path, digest, reader, device):
        self.mode, self.device, self.digest = "small", device, digest
        self.projection = None
        bank = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
        net = restore(Path(path).read_bytes(), digest, reader, bank)
        self.parameters = PEN_SIZE
        self.reader = Interpreter(reader.layer.names, weights=reader.fit)
        self.writer = checkpoint.redraw.native.Writer(reader.eye, net)


class FoldedWriting(VisualLanguage):
    """A single contextual visual trunk with a separate expressive writing route."""

    @classmethod
    def load(cls, reader_weights, reader_sha256, writer_weights, writer_sha256, *, device="cpu"):
        observer = reading.Reader.load(
            Path(reader_weights), arm="shared", checksum=reader_sha256, device=device
        )
        pen = _Folded(writer_weights, writer_sha256, observer, device)
        return cls(observer, pen, VisualInput(device=device, match=False), device)

    @classmethod
    def pretrained(cls, **options):
        raise ValueError("Use FoldedWriting.load with authenticated reader and pen")

    def inventory(self):
        from .visual_features import FeatureReader, PARAMETERS as CAMERA

        ink = self.writer.writer.model
        unique(ink)
        request = ink.page.request
        if not (
            self.context.arm == "shared"
            and self.context.eye is self.writer.writer.camera
            and self.writer.readout.net is self.context.layer.names
            and self.context.fit == request.digest
            and self.context.layer.encoder is request.encoder
        ):
            raise ValueError("Unshared visual state")
        image = self.layer.eye
        features = isinstance(image, FeatureReader)
        if features and image.context != self.context.fit:
            raise ValueError("Mismatched camera")
        paths = dict(
            eye=self.context.eye, trunk_and_heads=self.context.layer, writer=ink, line_camera=image.net
        )
        counts = {}
        actual = {}
        stored = {}
        for k, net in paths.items():
            if net.training:
                raise ValueError("Require serving state")
            counts[k] = 0
            for p in net.parameters():
                ptr = p.untyped_storage().data_ptr()
                if (
                    p.requires_grad
                    or ptr in actual
                    or p.untyped_storage().nbytes() != p.numel() * p.element_size()
                ):
                    raise ValueError("Unexpected, duplicated or trainable storage")
                actual[ptr] = p.untyped_storage().nbytes()
                counts[k] += p.numel()
            for buf in net.buffers():
                if buf.numel():
                    store = buf.untyped_storage()
                    stored[store.data_ptr()] = store.nbytes()
        if counts != dict(
            eye=reading.EYE,
            trunk_and_heads=reading.PARAMETERS - reading.EYE,
            writer=PEN_SIZE,
            line_camera=CAMERA if features else 247220,
        ):
            raise ValueError("Incomplete trained stack")
        return dict(
            **counts,
            total=sum(counts.values()),
            learned_bytes=sum(actual.values()),
            buffer_storage_bytes=sum(stored.values()),
            reader_weights=request.digest,
            writer_weights=self.writer.digest,
            camera_file=self.layer.weights[1],
            optical_table=getattr(getattr(self.context, "fixed", None), "signature", None),
            camera_mode=image.learning if features else "local",
            visual_cache=image.space.memory() if features else None,
            palette=checkpoint.BANK,
            arm="shared",
            writer_view="folded",
            shared_spelling=sum(p.numel() for p in self.writer.readout.net.parameters()),
            locked=True,
        )
