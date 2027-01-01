"""Pack only inference tensors. No source sentences enter this file."""

from __future__ import annotations

from hashlib import sha256
import numpy as np
import torch
from torch import nn

from equisymbol.portable_lines.pack import Tape
from equisymbol.phrase_runs import Lexicon
from .observations import tiles, local_ink, display_order


def fold(refine):
    if refine.arm != "pair":
        raise ValueError("The portable camera uses two axes")
    basis = torch.block_diag(refine.u, refine.v)
    return basis @ refine.layer.weight, basis @ refine.layer.bias


class Writer(Tape):
    def tensor(self, array, *, raw=False, half=False):
        # Keep every half vector aligned on a 16-bit boundary.
        if self.stream.tell() % 2:
            raise ValueError("Misaligned packet")
        super().tensor(array, raw=raw, half=half)

    def camera(self, eye):
        if eye.training:
            raise ValueError("Freeze the camera before exporting")
        self.eye(eye)
        weight, bias = fold(eye.refine)
        self.matrix(weight.numpy(), bias.numpy())
        if self.slot >= 100:
            raise ArithmeticError("Camera tape overran the boundary")
        return self.slot

    def field(self, net, runs, orders, ink):
        self.slot = 100
        assert len(orders) == 8287 and orders[0] == runs.gap and orders[95] == 0
        for a in (runs.nodes, runs.first, runs.scores, np.asarray(orders, dtype="<u2")):
            self.tensor(a, raw=True)
        x = torch.from_numpy(local_ink(ink))
        self.tensor(net.pixels(x)[orders].numpy(), half=True)
        self.linear(net.coordinates)
        self.linear(net.fuse)
        self.tensor(net.book.codes, raw=True)
        self.tensor(net.book.centers)
        self.tensor(net.book.special)
        self.tensor(net.sequence, half=True)
        self.layer(net.start)
        assert len(net.layers) == 12 and not net.training
        for layer in net.layers:
            self.linear(layer.qkv)
            self.linear(layer.out)
            self.layer(layer.norm)
            self.linear(layer.up)
            self.linear(layer.down)
            self.layer(layer.norm2)
        p = net.pick
        self.head(p.region, 2)
        self.linear(p.state)
        self.layer(p.normal)
        self.linear(p.mix)
        self.layer(p.output[0])
        self.head(p.output[-1], 66)
        self.tensor(p.length)
        if not (self.slot < 512 and self.ram <= 116 << 20):
            raise ValueError("Field exceeds WebAssembly memory")
        return self.slot


def alphabet():
    """Public alphabet, including shapes beyond the task-trained camera."""
    import base64
    from radial.ilm.tokens import lexicon

    codec = lexicon()
    table = codec.alphabet.spelling.tiles.table
    letters = "".join(x for x in table if x is not None)
    data = b"".join(table[ch] for ch in letters)
    if codec.code.side != 256 or len(data) != len(letters) * 256:
        raise ValueError("Incompatible input atlas or token codes")
    return dict(
        tiles=letters,
        tokens=[base64.b64encode(b).decode("ascii") for b in codec.alphabet.words],
        start=codec.start,
        vocab=codec.vocab,
    ), data


@torch.inference_mode()
def encode(eye, net, grid, trie):
    if not isinstance(net.layers, nn.ModuleList) or len(net.book.codes) != len(
        trie["keys"]
    ):
        raise ValueError("Reader and physical vocabulary must match")
    dictionary = Lexicon(trie["keys"], trie["scores"])
    order, inverse = display_order(grid)
    plane = tiles(grid)
    data = Writer()
    camera = data.camera(eye.eval().cpu())
    body = data.field(net.eval().cpu(), dictionary, order, plane)
    weights = data.stream.getvalue()
    assert len(weights) == sum(v[1] for v in data.tensors)
    return (
        dict(
            eyeEnd=camera,
            bodyEnd=body,
            tensors=data.tensors,
            arena=data.ram,
            weightBytes=len(weights),
            weightSha=sha256(weights).hexdigest(),
            frame=inverse,
            alphabet="".join(grid.keys[i] if i else "\ufffc" for i in order),
        ),
        weights,
    )
