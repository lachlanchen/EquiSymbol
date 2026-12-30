"""Export only the field, line and visible reply paths used on ordinary print.

The input alphabet used in the portable edition permits precomputing the learned
visual embedding of every registered cell. Unregistered crops remain available
for return but get a zero measurement and a missing lexical key in the reader.
"""

from __future__ import annotations

from base64 import b64encode
import io
import json
from hashlib import sha256
import re

import numpy as np
import torch

LINE = "190829e402143241ecbbecbf922ff097e11fd43d0afea74509e16fe04bb676b0"
ROOT = "6fb94499dea0ce542282d7e88202a8c0968f8b2077e29da9ba696fa3ddf414a3"


class Tape:
    def __init__(self):
        self.slot = 0
        self.stream = io.BytesIO()
        self.tensors = []
        self.ram = 0

    def tensor(self, array, *, half=False, raw=False):
        x = np.asarray(array)
        if raw:
            assert x.dtype.kind in "fiub"
        else:
            x = x.astype("<f2" if half else "<f4", copy=False)
            if not np.isfinite(x).all():
                raise ArithmeticError("Non-finite coefficient")
        self.tensors.append([self.slot, x.nbytes, int(half)])
        self.ram += (x.nbytes * (1 + int(half)) + 15) // 16 * 16
        self.slot += 1
        self.stream.write(x.tobytes())

    def layer(self, layer):
        self.tensor(layer.weight)
        self.tensor(layer.bias)

    def matrix(self, w, b):
        d, k = w.shape
        assert d % 16 == 0 and b.shape == (d,)
        self.tensor(w.reshape(d // 16, 16, k).transpose(0, 2, 1), half=True)
        self.tensor(b)

    def linear(self, m):
        self.matrix(
            m.weight.detach().numpy(),
            m.bias.detach().numpy() if m.bias is not None else np.zeros(m.out_features),
        )

    def head(self, m, count):
        self.tensor(m.weight[:count])
        self.tensor(m.bias[:count])

    def conv(self, conv, bn):
        assert not bn.training and conv.bias is None
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        rows = conv.weight * scale[:, None, None, None]
        self.matrix(
            rows.permute(0, 2, 3, 1).flatten(1).numpy(),
            (bn.bias - bn.running_mean * scale).numpy(),
        )

    def eye(self, eye):
        m = eye.scan.network
        for layer in [
            m[0],
            m[1],
            m[2].f[0],
            m[2].f[1:3],
            m[3],
            m[4].f[0],
            m[4].f[1:3],
            m[5],
            m[6:8],
        ]:
            self.conv(layer[0], layer[1])
        for layer in eye.context[:-1]:
            self.tensor(layer.local.weight[:, 0].T)
            self.layer(layer.qkv[0])
            self.linear(layer.qkv[1])
            self.linear(layer.merge)
            self.layer(layer.expand[0])
            self.linear(layer.expand[1])
            self.linear(layer.expand[3])
        self.layer(eye.context[-1])
        self.linear(eye.map)
        self.tensor(eye.contrast)
        assert self.slot < 100
        return self.slot

    def body(self, net, runs, ranks, features):
        if len(ranks) != 95 or ranks[0] != runs.gap or 0 in ranks:
            raise ValueError("Incomplete visual alphabet")
        self.slot = 100
        for z in (runs.nodes, runs.first, runs.scores, np.asarray([*ranks, 0], "<u2")):
            self.tensor(z, raw=True)
        self.tensor(np.concatenate([features, np.zeros((1, 384))]))
        base = net.base
        self.linear(base.pixels)
        self.linear(base.coordinates)
        self.linear(base.fuse)
        self.tensor(base.book.codes, raw=True)
        self.tensor(base.book.centers)
        self.tensor(base.book.special)
        self.tensor(base.sequence, half=True)
        self.layer(base.start)
        assert len(base.layers) == 12
        for layer in base.layers:
            self.linear(layer.qkv)
            self.linear(layer.out)
            self.layer(layer.norm)
            self.linear(layer.up)
            self.linear(layer.down)
            self.layer(layer.norm2)
        p = base.pick
        self.head(p.region, 2)
        self.linear(p.state)
        self.layer(p.normal)
        self.linear(p.mix)
        self.layer(p.output[0])
        self.head(p.output[-1], 66)
        self.tensor(p.length)
        for classifier, k in ((net.decision, 1), (net.extend, 8)):
            self.layer(classifier[0])
            self.linear(classifier[1])
            self.head(classifier[-1], k)
        assert self.slot < 512 and self.ram < 116 << 20
        return self.slot


def code_palette(cells, chars, reader):
    from radial.ilm.tokens import lexicon

    joint = lexicon()
    if any(
        g.width != 32 or g.height != 32 or joint.known(g) != c
        for g, c in zip(cells, chars, strict=True)
    ):
        raise ValueError("Camera and palette differ")
    data = {v.rgba: i for i, v in enumerate(cells)}
    bank = [[data[g.rgba] for g in word.cells] for word in reader.words]
    # This dictionary is used only at exchange time. The attention kernels
    # get no token or string information from it.
    codes = {
        i: v.decode()
        for i, v in enumerate(joint.alphabet.words)
        if re.fullmatch(rb"[ -~]+", v)
    }
    return dict(
        bank=bank,
        vocab=joint.vocab,
        tokens=codes,
        side=joint.code.side,
        start=joint.start,
        alphabet="".join(chars),
        rgba=b64encode(b"".join(v.rgba for v in cells)).decode(),
    )


@torch.inference_mode()
def trained():
    from research.stream_camera.emit import native
    from equisymbol import paper_reader

    if paper_reader.ROOT != ROOT:
        raise ValueError("Reader release changed")
    base, reader = native("cpu")
    if reader.sensor.release != LINE or reader.base is not base or base.mode != "words":
        raise ValueError("Wrong release")
    return reader


@torch.inference_mode()
def encode(reader):
    from equisymbol.line_capture import symbols

    s = reader.base.system
    cells, frame, chars = symbols()
    p = code_palette(cells, chars, reader)
    weights = Tape()
    eye_end = weights.eye(reader.sensor.network)
    grid, special = s.cache.lookup(s.language.writer.writer.camera, cells)
    body_end = weights.body(
        s.attention.scorer,
        s.attention.lexicon,
        [s._key(c) for c in cells],
        grid.numpy(),
    )
    chunk = weights.stream.getvalue()
    p.update(
        frame=frame,
        eyeEnd=eye_end,
        bodyEnd=body_end,
        line=LINE,
        reader=ROOT,
        tensors=weights.tensors,
        weightBytes=len(chunk),
        parametersRAM=weights.ram,
        cacheMisses=special,
        digest=sha256(chunk).hexdigest(),
    )
    return p, chunk


def embedded(spec):
    return json.dumps(spec, ensure_ascii=True, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
