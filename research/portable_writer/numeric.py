"""A separate dense batch implementation of the signed block law.

Use the original coefficient tensors, with no call to the exporter or its
matrix-order map. Each projection recomputes activation scales for all positions
simultaneously. Self-attention uses a triangular mask, without incremental state.
"""

import numpy as np


def activation(a):
    x = np.asarray(a, dtype="f4")
    peak = np.abs(x).max(axis=-1, keepdims=True)
    scale = np.where(peak > 0, peak * np.float32(1.0 / 8191), np.float32(1))
    q = np.rint(x / scale).astype(np.int32)
    assert np.max(np.abs(q)) <= 8191
    return q, scale


class Parallel:
    def __init__(self, tensors):
        self.raw = tensors
        self.mat = {}
        for name, a in tensors.items():
            if a.ndim == 2 and name.endswith(".weight"):
                y = a.reshape(len(a), -1, 128)
                p = np.abs(y.astype("f8")).max(axis=-1)
                sigma = np.where(p > 0, p / 127, 1.0).astype("f4")
                z = np.rint(y / sigma[:, :, None]).astype("i4")
                assert np.abs(z).max() <= 127
                self.mat[name] = (z, sigma)

    def data(self, name):
        return self.raw[name]

    def linear(self, name, x, embedding=False):
        q, r = self.mat[name + ".weight"]
        a, t = activation(x)
        a = a.reshape(len(a), -1, 128)
        # Each sum is exact. Scales are applied only after a complete block.
        prod = np.einsum("ibk,jbk->ijb", a, q, dtype=np.int32, optimize=False)
        y = np.cumsum(prod.astype("f4") * r[None, :, :], axis=-1)[:, :, -1] * t
        return y + self.raw["bias" if embedding else name + ".bias"]

    def norm(self, name, x):
        z = x.astype("f8")
        z -= z.mean(-1, keepdims=True)
        y = z / np.sqrt(np.mean(z * z, -1, keepdims=True) + 1e-5)
        return y.astype("f4") * self.data(name + ".weight") + self.data(name + ".bias")

    @staticmethod
    def attention(q, k, v, causal):
        q, k, v = (
            x.reshape(len(x), 8, 64).transpose(1, 0, 2).astype("f8") for x in (q, k, v)
        )
        z = (q @ k.transpose(0, 2, 1)) / 8
        if causal:
            z[:, np.triu(np.ones((q.shape[1], q.shape[1]), dtype=bool), 1)] = -np.inf
        p = np.exp(z - z.max(axis=-1, keepdims=True))
        value = (p / p.sum(axis=-1, keepdims=True)) @ v
        return value.transpose(1, 0, 2).reshape(-1, 512).astype("f4")

    def stack(self, ids, source=None):
        stem = "decoder." if source is not None else "encoder."
        q, r = self.mat[stem + "embed.weight"]
        x = (q[ids].astype("f4") * r[ids, :, None]).reshape(len(ids), 512) * np.float32(
            np.sqrt(512)
        ) + self.data(stem + "position")[: len(ids)]
        for layer in range(6):
            name = stem + "layers." + str(layer) + "."
            keys = np.split(self.linear(name + "qkv", x), 3, axis=-1)
            mix = self.attention(*keys, source is not None)
            x = self.norm(name + "after", x + self.linear(name + "combine", mix))
            if source is not None:
                top = self.linear(name + "to_query", x)
                key, value = np.split(self.linear(name + "to_kv", source), 2, axis=-1)
                mix = self.attention(top, key, value, False)
                x = self.norm(name + "middle", x + self.linear(name + "out", mix))
            wide = self.linear(name + "expand", x)
            gate = (wide / (1 + np.exp(-wide.astype("f8")))).astype("f4")
            x = self.norm(name + "final", x + self.linear(name + "reduce", gate))
        return x

    def predict(self, ids, prefix):
        source = self.stack(ids)
        sequence = self.stack(prefix, source)
        scores = self.linear("decoder.embed", sequence, True)
        return source, sequence, scores[:, 1:]
