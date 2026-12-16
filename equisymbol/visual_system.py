"""One trained visual state for input, selective reading, drawing and writing.

A release contains one set of recurrent weights. The pen borrows the same
encoder, and only the paint operation can apply the restoration gains.
The on-disk file holds only the selected task weights. The eye, palette and
the original line detector, when selected, are shared installation assets.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load
import torch

from radial.ilm import checkpoint, small_pen
from radial.stream_page_fill import Interpreter
from . import context_reader as reading, context_writing, folded_writing
from . import visual_cache, visual_features, visual_recall
from .vision import PREDICT, VisualInput
from .visual_language import VisualLanguage, _IntegratedPen

FORMAT = "equisymbol/one-model/1"
PENS = {
    "guided": small_pen.PARAMETERS,
    "context": context_writing.PEN_SIZE,
    "folded": folded_writing.PEN_SIZE,
}


@dataclass(frozen=True)
class Configuration:
    scanner: str
    spans: str
    drawing: str
    pen: str
    reuse: bool

    def __post_init__(self):
        if (
            self.scanner not in ("local", "joint")
            or self.spans not in ("original", "ordinary", "interaction")
            or self.drawing not in ("shared", "canvas", "recall")
            or self.pen not in PENS
            or not isinstance(self.reuse, bool)
        ):
            raise ValueError("Unknown visual architecture")
        if self.scanner == "local" and self.spans != "original":
            raise ValueError("The fitted continuations require the Joint optical layer")

    def inventory(self):
        return {
            "eye": reading.EYE,
            "trunk_and_heads": reading.PARAMETERS
            - reading.EYE
            + (visual_recall.GAINS if self.drawing == "recall" else 0),
            "writer": PENS[self.pen],
            "line_camera": visual_features.PARAMETERS if self.scanner == "joint" else 247220,
        }


def digest(b):
    return sha256(b).hexdigest()


def checked(path, pin):
    data = Path(path).read_bytes()
    if digest(data) != pin:
        raise ValueError("Changed model file " + Path(path).name)
    return data


def partition(k):
    """Partition the reader, including its buffers, by the only permitted edits."""
    if k == "length" or k.startswith(("late.", "blocks.", "ends.")):
        return "spans"
    if k == "gains" or k.startswith("canvas."):
        return "drawing"
    return "shared"


def signature(state):
    """Length-delimited tensor metadata and bytes, independent of file ordering."""
    h = sha256(b"EquiSymbol visual system state v1\0")
    for k, t in sorted(state.items()):
        raw = t.detach().cpu().contiguous()
        header = json.dumps(
            [k, str(raw.dtype), list(raw.shape), raw.numel() * raw.element_size()], separators=(",", ":")
        ).encode()
        h.update(len(header).to_bytes(8, "big"))
        h.update(header)
        h.update(raw.reshape(-1).view(torch.uint8).numpy().tobytes())
    if not state:
        raise ValueError("Empty state")
    return h.hexdigest()


def blocks(state):
    out = {}
    for k, v in state.items():
        owner, dot, field = k.partition(".")
        if not dot or owner not in ("reader", "pen", "joint") or not field:
            raise ValueError("Unexpected visual tensor: " + k)
        role = partition(field) if owner == "reader" else owner
        out.setdefault(role, {})[field] = v
    return {k: signature(values) for k, values in out.items()}


def take(net, name, state, device):
    own = {}
    for k, t in net.state_dict().items():
        address = name + "." + k
        value = state.pop(address, None)
        if (
            value is None
            or value.shape != t.shape
            or value.dtype != t.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Invalid tensor " + address)
        own[k] = value
    net.load_state_dict(own, strict=True)
    return net.eval().requires_grad_(False).to(device)


class _Pen(_IntegratedPen):
    def __init__(self, reader, net, pin):
        self.mode, self.device, self.digest = "small", reader.device, pin
        self.projection = None
        self.reader = Interpreter(reader.layer.names, weights=reader.fit)
        self.parameters = sum(t.numel() for t in net.parameters())
        self.writer = checkpoint.redraw.native.Writer(reader.eye, net)


def writer(reader, name, state):
    bank = checkpoint.read_pictures(checkpoint.BANK, file=checkpoint.FILES / "paint.u8")
    if name == "folded":
        net = folded_writing.new(reader, bank)
    else:
        net = small_pen.new_writer(bank)
        if name == "context":
            net = context_writing.bind(net.to(reader.device), reader, name)
    net = take(net, "pen", state, reader.device)
    if name == "folded":
        folded_writing.unique(net)
    return net


def scanner(reader, selected, state, root, assets, state_digest):
    if selected.reuse:
        table = visual_cache.Table.restore(
            visual_cache.references(), (root / "optical.bin").read_bytes(), assets["optical"]
        )
        reader = visual_cache.PreparedReader(reader, table)
    if selected.scanner == "local":
        if assets["camera"] != PREDICT[1]:
            raise ValueError("Wrong local camera")
        return reader, VisualInput(device=reader.device, match=False)
    net = take(visual_features.Camera(), "joint", state, reader.device).to(
        memory_format=torch.channels_last
    )
    with torch.inference_mode():
        space = reader.fixed.space(reader) if selected.reuse else visual_features.Space.build(reader)
    cam = visual_features.FeatureReader(net, space, assets["camera"])
    cam.context, cam.training_context, cam.learning = reader.fit, assets["parent"], "joint"
    return reader, VisualInput(
        device=reader.device, match=False, reader=cam, weights=(root / "state.safetensors", state_digest)
    )


class VisualSystem(VisualLanguage):
    """Restore one released model and use the ordinary visual language interface."""

    @classmethod
    def load(cls, directory, checksum, *, device="cpu"):
        root = Path(directory)
        manifest = json.loads(checked(root / "model.json", checksum))
        if manifest.get("format") != FORMAT:
            raise ValueError("Unknown visual system format")
        cfg = Configuration(**manifest["configuration"])
        expected = cfg.inventory()
        if expected != manifest["inventory"]:
            raise ValueError("Inconsistent architecture")
        assets = manifest["sources"]
        required = {"reader", "parent", "camera", "writer", "eye"}
        if cfg.drawing != "shared":
            required.add("drawing")
        if cfg.reuse:
            required.add("optical")
        if set(assets) != required or any(
            not isinstance(p, str) or len(p) != 64 or any(c not in "0123456789abcdef" for c in p)
            for p in assets.values()
        ):
            raise ValueError("Supply the digest of every active source")
        if (cfg.spans == "original") != (assets["reader"] == assets["parent"]):
            raise ValueError("Invalid reservation of the scoring layers")
        state = load(checked(root / "state.safetensors", manifest["state"]))
        if blocks(state) != manifest["blocks"]:
            raise ValueError("Inconsistent component signatures")
        if manifest["blocks"]["shared"] != manifest["shared"]:
            raise ValueError("Inconsistent trunk")
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            core = (
                reading.ContextReader()
                if cfg.drawing == "shared"
                else visual_recall.RecalledReader(cfg.drawing)
            )
            core = take(core, "reader", state, device)
            eye = reading.camera(device=device)
            if signature(eye.state_dict()) != assets["eye"]:
                raise ValueError("Changed visual encoder")
            reader = reading.Reader(core, eye, "shared", manifest["state"])
            reader, layer = scanner(reader, cfg, state, root, assets, manifest["state"])
            ink = _Pen(reader, writer(reader, cfg.pen, state), assets["writer"])
            if state:
                raise ValueError("Unclaimed model weights")
            model = cls(reader, ink, layer, reader.device)
            model.configuration = cfg
            model.release = checksum
            model.origin = assets
            model.inventory()
            return model

    @classmethod
    def pretrained(cls, *, directory, checksum, device="cpu"):
        return cls.load(directory, checksum, device=device)

    def with_features(self, *args, **kwargs):
        raise ValueError("The optical layer is part of the release")

    def inventory(self):
        """Count each trained allocation once. Reject duplicated ownership."""
        cfg = self.configuration
        eye = self.context.eye
        core = self.context.layer
        pen = self.writer.writer.model
        camera = self.layer.eye
        if self.writer.writer.camera is not eye or self.writer.readout.net is not core.names:
            raise ValueError("Changed optical or spelling layer")
        if cfg.pen != "guided":
            source = pen.page.request
            if source.encoder is not core.encoder or source.digest != self.context.fit:
                raise ValueError("The pen must use the reader's own trained encoder")
        if cfg.pen == "folded":
            folded_writing.unique(pen)
        owned = {}
        buffers = {}
        counts = {}
        for group, m in dict(eye=eye, trunk_and_heads=core, writer=pen, line_camera=camera.net).items():
            if m.training:
                raise ValueError("Require eval mode")
            counts[group] = 0
            for p in m.parameters():
                address = p.untyped_storage().data_ptr()
                if p.requires_grad or address in owned:
                    raise ValueError("Shared parameters must have a single owner")
                owned[address] = p
                counts[group] += p.numel()
            for b in m.buffers():
                if b.numel():
                    storage = b.untyped_storage()
                    buffers[storage.data_ptr()] = storage.nbytes()
        if counts != cfg.inventory():
            raise ValueError("Wrong parameter count")
        return dict(
            **counts,
            total=sum(counts.values()),
            learned_bytes=sum(t.numel() * t.element_size() for t in owned.values()),
            buffer_storage_bytes=sum(buffers.values()),
            reader_weights=self.context.fit,
            writer_weights=self.writer.digest,
            camera_file=self.origin["camera"],
            optical_table=getattr(getattr(self.context, "fixed", None), "signature", None),
            camera_mode=cfg.scanner,
            visual_cache=camera.space.memory() if cfg.scanner == "joint" else None,
            palette=checkpoint.BANK,
            arm=cfg.spans,
            drawing=cfg.drawing,
            writer_view=cfg.pen,
            shared_spelling=sum(t.numel() for t in core.names.parameters()),
            locked=True,
            release=self.release,
        )
