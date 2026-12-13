"""Picture output with the verified eight-bit language backbone on CPU.

Reuse the floating-point optical paths and adapters. The vocabulary supports
exactly the two operations consumed by Adapter plus device/gradient metadata.
No implicit float vocabulary or second language model is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from torch.nn import functional as F
from safetensors.torch import load_file

from .stream_affinity import AffinityWriter, second
from .stream_codec import END
from .stream_interleaved import Adapter
from .stream_mix_decode import Decoder
from .stream_mixed_writer import Writer, ADAPTER, OPTICS, HERE, Reader, checked_weights, file_hash
from .stream_precision import PackedLM, PackedDecoder

CARD = "evidence/stream-v1/assistant/int8.json"
INT8 = "5b5d30b35468c43a62c7462305c1f6a7ac2d0044de3aa29baa1893f087b041f7"
VISUAL = "4b4529032531791172ba0748612b5500126a74c205b65e6167116518236a3294"


@dataclass(frozen=True, eq=False)
class Vocabulary:
    """Two views of one dictionary. Lookups may include visual control tags.
    Predictions stop at the last admissible word, including the end symbol.
    """

    decoder: PackedDecoder
    predict: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.decoder, PackedDecoder)
            or self.decoder.model.training
            or self.device.type != "cpu"
        ):
            raise ValueError("Frozen CPU vocabulary required")

    @property
    def device(self):
        return self.decoder.model.dic.unpack.device

    def detach(self):
        return self

    def __getitem__(self, index):
        if self.predict or index != slice(None, END + 1):
            raise ValueError("Only a single readout through EOS is defined")
        return Vocabulary(self.decoder, True)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if len(args) != 2 or not isinstance(args[1], cls):
            return NotImplemented
        x, table = args
        if func is F.embedding and not table.predict:
            defaults = {
                "padding_idx": None,
                "max_norm": None,
                "norm_type": 2.0,
                "scale_grad_by_freq": False,
                "sparse": False,
            }
            if any(k not in defaults or defaults[k] != v for k, v in (kwargs or {}).items()):
                raise ValueError("Unsupported change to a frozen embedding")
            return table.decoder.embed(x)
        if func is F.linear and table.predict and not kwargs:
            return table.decoder.readout(x)[..., : END + 1]
        return NotImplemented


def manifest(root, name, expected):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not expected or file_hash(path) != expected:
        raise ValueError("Unverified release")
    return json.loads(path.read_bytes())


def require(agent, card, root):
    net = agent.model.language
    if (
        agent.basis != "int8"
        or agent.mode != "dialogue"
        or not isinstance(net, PackedLM)
        or net.training
        or agent.model._session.model is not net
    ):
        raise ValueError("Use Model.load on the CPU int8 card in dialogue mode")
    if card != manifest(root, CARD, INT8):
        raise ValueError("Expect the eight-bit assistant card")
    name = card["language"]["file"]
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Bad release root")
    checked_weights(net, path, card["bindings"][name])
    return net


def restore(module, root, h):
    path = (root / h["file"]).resolve()
    if not path.is_relative_to(root) or file_hash(path) != h["weights"]:
        raise ValueError("Damaged adapter")
    module.load_state_dict(load_file(str(path)), strict=True)
    return module.eval().requires_grad_(False)


def adapters(root, agent, card, expected):
    net = require(agent, card, root)
    h = manifest(root, ADAPTER, expected)
    if (
        expected != VISUAL
        or h["arm"] != "visual"
        or h["base_head_active"]
        or h["base"]["weights"] != card["parent_language"]
    ):
        raise ValueError("Incorrect visual adapter or language parent")
    reader = Reader.load(root / OPTICS, expected=h["descriptors"]["manifest"], device="cpu")
    a = Adapter(net.cfg, h["drawing_dim"])
    if a.learned != h["trainable"] or h["drawing_dim"] != reader.views * reader.model.output:
        raise ValueError("Changed visual adapter")
    return net, reader, restore(a, root, h)


class PackedWords(Writer):
    def __init__(self, agent, net, reader, adapter):
        self.joint = agent.joint
        self.reader = reader
        self.decoder = Decoder(net, adapter, Vocabulary(agent.model._session))
        self.guard = agent.guard

    @classmethod
    def attach(cls, agent, card, expected=VISUAL, *, root=HERE):
        with agent.guard:
            return cls(agent, *adapters(Path(root).resolve(), agent, card, expected))


class PackedAffinity(AffinityWriter):
    def __init__(self, agent, net, reader, adapter, metric):
        self.joint = agent.joint
        self.reader = reader
        self.decoder = Decoder(net, adapter, Vocabulary(agent.model._session))
        self.guard = agent.guard
        self.metric = metric

    @classmethod
    def attach(cls, agent, card, expected=VISUAL, *, root=HERE):
        root = Path(root).resolve()
        with agent.guard:
            return cls(agent, *adapters(root, agent, card, expected), second("cpu", root))
