"""Public visual reader restoration without exam or training dependencies."""

from __future__ import annotations
from pathlib import Path
import json
import torch
from .stream_shelf import file_hash
from .stream_codec import StreamCodec
from .stream_actions import Alphabet, Spellings
from .stream_raster import Tiles
from .stream_tape import Joint
from .stream_visual_selection import Selector, ARMS, backbone_features

ROOT = Path(__file__).resolve().parents[1]
CARD = Path("evidence/stream-v1/assistant/model.json")
PIN = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
PREFIX = CARD.parent.parent / "visual-selection"
CHECKPOINT = Path(".local/stream-v1/visual-selection")
CODEC = "models/glyph-stream/bytes.json"


def asset(root, path, pin):
    f = (root / path).resolve()
    if not f.is_relative_to(root) or not pin or len(pin) != 64 or file_hash(f) != pin:
        raise ValueError("Reader asset changed")
    return f


def lexicon(root=ROOT):
    root = Path(root).resolve()
    m = json.loads(asset(root, CARD, PIN).read_bytes())
    codec = StreamCodec.load(asset(root, CODEC, m["bindings"][CODEC]))
    path = Path(m["assets"]["palette"])
    val = Tiles.load(root / path.parent, expected=m["bindings"][str(path)])
    return codec, Joint(Alphabet.native(Spellings(val), codec))


def frozen(device, root=ROOT):
    from .ink_model import restore_language

    root = Path(root).resolve()
    m = json.loads(asset(root, CARD, PIN).read_bytes())
    lang = m["language"]
    path = lang["file"]
    net, extra = restore_language(root / path, lang["config"], m["bindings"][path], device=device)
    net.eval().requires_grad_(False)
    n = sum(p.numel() for p in net.parameters())
    if extra is not None or n != 79524480:
        raise ValueError("Expected native language model")
    return net, dict(weights=m["bindings"][path], parameters=n)


class Core:
    """No support spelling table is passed to the optical network."""

    def __init__(self, layer, net=None):
        if (layer.arm == "optical") != (net is None) or (net is not None and net.training):
            raise ValueError("Invalid language attachment")
        self.layer = layer
        self.net = net
        self.device = next(layer.parameters()).device
        self.table = net.dic().detach() if net is not None else None

    def __call__(self, rows, raster, suppress=False):
        features = None if self.net is None else backbone_features(self.net, self.table, rows)
        return self.layer(rows, raster, features, suppress=suppress)

    @classmethod
    def load(cls, arm, seal, device="cpu", *, root=ROOT, shared=None):
        from safetensors.torch import load_file

        if arm not in ARMS or not seal:
            raise ValueError("Supply a recorded fit")
        root = Path(root).resolve()
        receipt = json.loads(asset(root, PREFIX / f"fit-{arm}.json", seal).read_bytes())
        if receipt["arm"] != arm or receipt["version"] != "visual-interval/1":
            raise ValueError("Different visual reader")
        net = None
        if arm != "optical":
            if receipt["language"]["card"] != PIN:
                raise ValueError("Wrong backbone")
            if shared is None:
                net, description = frozen(device, root)
                if description["weights"] != receipt["language"]["weights"]:
                    raise ValueError("Wrong language state")
            else:
                agent, card = shared
                if (
                    card != json.loads(asset(root, CARD, PIN).read_bytes())
                    or agent.mode != "dialogue"
                    or agent.basis != "direct"
                ):
                    raise ValueError("Use the original language weights")
                net = agent.model.language
                if (
                    net.training
                    or next(net.parameters()).device != torch.empty((), device=device).device
                ):
                    raise ValueError("Unavailable shared model")
        elif shared is not None:
            raise ValueError("No language model for the optical reader")
        layer = Selector(arm).eval()
        state = load_file(str(asset(root, receipt["file"], receipt["weights"])))
        layer.load_state_dict(state, strict=True)
        if receipt["trainable"] != sum(p.numel() for p in layer.parameters()):
            raise ValueError("Reader count")
        return cls(layer.requires_grad_(False).to(device), net), receipt
