"""Compress the multilingual instructor onto the frozen visual vocabulary."""

from __future__ import annotations

from time import perf_counter
import sys
import math
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from equisymbol.phrase_reader import BOOKS, D, SIZE, SLICE, SPECIAL, Reader
from research.glyph_law.inputs import bounds
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.question_change import paths as d
from . import prepare as p

SEED = 603189
ARMS = ("bound", "permuted")
OUT = p.PUBLIC / "initial.json"
FILE = p.PRIVATE / "start.safetensors"
CODE = ("equisymbol/phrase_reader.py", "research/visual_phrases/initialize.py")


def bind(pin):
    return dict(
        protocol=p.PROTOCOL,
        course=pin,
        model=p.REVISION,
        seed=SEED,
        steps=24,
        chunk=8,
        code={k: d.digest(k) for k in CODE},
    )


def guard(start):
    cost = resources(start)
    if (
        cost["allocated"] > 20 * 2**30
        or cost["swap"]
        or cost["cgroup_peak"] > 20 * 2**30
        or cost["wall_seconds"] > 7200
    ):
        raise RuntimeError("Resource limit")
    return cost


def order(rows, arm):
    if arm not in ARMS or rows <= SPECIAL:
        raise ValueError("Wrong comparison")
    ids = np.arange(rows)
    if arm == "permuted":
        np.random.Generator(np.random.PCG64(SEED)).shuffle(ids[SPECIAL:])
    return torch.from_numpy(ids)


@torch.no_grad()
def quantize(words, *, steps=24, chunk=8):
    """Independent Lloyd assignments for every optical vocabulary subvector."""
    n, h = words.shape
    if n <= SIZE or h != D or words.dtype != torch.float32 or steps <= 0:
        raise ValueError("Need a full-precision word table")
    cube = words.view(n, BOOKS, SLICE).transpose(0, 1).contiguous()
    rng = np.random.Generator(np.random.PCG64(SEED))
    ix = np.stack([rng.choice(n, SIZE, replace=False) for _ in range(BOOKS)])
    centers = cube[torch.arange(BOOKS)[:, None], torch.from_numpy(ix)]
    assignments = torch.empty((BOOKS, n), device=cube.device, dtype=torch.uint8)
    residual = torch.zeros(steps + 1, device=cube.device, dtype=torch.float64)
    for a in range(0, BOOKS, chunk):
        x = cube[a : a + chunk]
        c = centers[a : a + chunk]
        for i in range(steps + 1):
            # The squared length of x is constant across centers.
            score = torch.baddbmm(c.square().sum(-1)[:, None, :], x, c.transpose(1, 2), alpha=-2)
            key = score.argmin(-1)
            where = key[..., None].expand_as(x)
            distance = (x - c.gather(1, where)).square().sum(dtype=torch.float64)
            residual[i] += distance
            if i < steps:
                count = c.new_zeros(c.shape[:2]).scatter_add_(
                    1, key, torch.ones_like(key, dtype=c.dtype)
                )
                average = torch.zeros_like(c).scatter_add_(1, where, x) / count.clamp_min(1)[..., None]
                c.copy_(torch.where((count == 0)[..., None], c, average))
            else:
                assignments[a : a + chunk] = key
    residual = residual.cpu().numpy()
    assert np.isfinite(residual).all() and residual[-1] <= residual[0] + 1e-6
    assert (np.diff(residual) <= 1e-5 * np.maximum(1.0, residual[:-1])).all()
    return centers.flatten(0, 1), assignments.T.contiguous(), residual.tolist()


@torch.no_grad()
def copy_layers(net, src):
    # Both visual fields share the original unspecialized segment convention.
    net.sequence.copy_(
        src["embeddings.position_embeddings.weight"] + src["embeddings.token_type_embeddings.weight"][0]
    )
    for par in ("weight", "bias"):
        getattr(net.start, par).copy_(src["embeddings.LayerNorm." + par])
    picked = {
        "out": "attention.output.dense",
        "norm": "attention.output.LayerNorm",
        "up": "intermediate.dense",
        "down": "output.dense",
        "norm2": "output.LayerNorm",
    }
    assert len(net.extra) == len(net.layers) == 6
    for i in range(12):
        layer = (net.extra if i % 2 else net.layers)[i // 2]
        prefix = f"encoder.layer.{i}."
        for par in ("weight", "bias"):
            combined = torch.cat(
                [
                    src[prefix + "attention.self." + name + "." + par]
                    for name in ("query", "key", "value")
                ]
            )
            getattr(layer.qkv, par).copy_(combined)
            for part, full in picked.items():
                getattr(getattr(layer, part), par).copy_(src[prefix + full + "." + par])


@torch.no_grad()
def reference(net, src):
    """Reconstruct original unfused, uncompressed encoder on a fixed, padded input."""
    ids = torch.tensor(
        [[0, 57, 2331, 111, 33, 777, 2, 2, 1121, 2, 1], [0, 556, 43, 6, 2, 2, 31, 11, 134, 63, 2]]
    )
    visible = (ids != 1)[:, None, None, :]
    e = src["embeddings.word_embeddings.weight"][ids]
    raw = (
        e
        + src["embeddings.position_embeddings.weight"][: ids.size(1)]
        + src["embeddings.token_type_embeddings.weight"][0]
    )
    prefix = "embeddings."

    def norm(x, name):
        return nn.functional.layer_norm(
            x, (D,), src[prefix + name + ".weight"], src[prefix + name + ".bias"], 1e-12
        )

    def dense(x, name):
        return nn.functional.linear(x, src[prefix + name + ".weight"], src[prefix + name + ".bias"])

    x = norm(raw, "LayerNorm")
    y = net.start(e + net.sequence[: ids.size(1)])
    drift = []
    for i in range(12):
        prefix = f"encoder.layer.{i}."
        q, k, v = [
            dense(x, "attention.self." + name).reshape(*ids.shape, 12, 32).transpose(1, 2)
            for name in ("query", "key", "value")
        ]
        a = (q @ k.transpose(2, 3) / math.sqrt(32)).masked_fill(~visible, -torch.inf).softmax(-1)
        x = norm(
            x + dense((a @ v).transpose(1, 2).reshape_as(x), "attention.output.dense"),
            "attention.output.LayerNorm",
        )
        x = norm(
            x + dense(nn.functional.gelu(dense(x, "intermediate.dense")), "output.dense"),
            "output.LayerNorm",
        )
        y = (net.extra if i % 2 else net.layers)[i // 2](y, visible)
        drift.append(float((x - y).abs().max()))
    assert max(drift) < 0.001
    return drift


def restore(pin, arm, device):
    result = d.read(OUT, pin)
    assert result["bindings"] == bind(result["bindings"]["course"])
    n = result["size"]
    net = Reader(n, twelve=True)
    net.load_state_dict(load_file(str(d.check(FILE, result["state"]))))
    ids = order(n, arm)
    net.book.codes.copy_(net.book.codes.index_select(0, ids))
    return net.to(device)


@torch.no_grad()
def main(pin):
    start = perf_counter()
    bounds(20, True)
    if OUT.exists() or FILE.exists():
        raise FileExistsError("Preserve original initializer")
    course = p.verify(pin)
    setup = bind(pin)
    src = torch.load(p.assets() / "pytorch_model.bin", weights_only=True, map_location="cpu")
    total = sum(x.numel() for x in src.values())
    assert total == 117653760 and len(src) == 199
    ids = torch.from_numpy(np.load(p.PRIVATE / "embedding.npy", allow_pickle=False)).long()
    assert (
        ids[:SPECIAL].tolist() == [0, 1, 2, 3, 6]
        and len(ids) == len(ids.unique()) == course["lexicon"]["size"]
    )
    words = src["embeddings.word_embeddings.weight"][ids]
    torch.manual_seed(SEED)
    net = Reader(len(words), twelve=True).eval()
    copy_layers(net, src)
    transfer = reference(net, src)
    with job(0.52) as run:
        before = energy(run.gpus)
        ctr, code, curve = quantize(
            words[SPECIAL:].to(run.device), steps=setup["steps"], chunk=setup["chunk"]
        )
        net.book.codes[SPECIAL:] = code.cpu()
        net.book.centers.copy_(ctr.cpu())
        net.book.special.copy_(words[:SPECIAL])
        rebuilt = net.book(torch.arange(len(ids)))
        assert torch.equal(rebuilt[:SPECIAL], words[:SPECIAL])
        error = (rebuilt - words).square().sum(dtype=torch.float64)
        assert math.isclose(float(error), curve[-1], rel_tol=1e-6)
        total_norm = words[SPECIAL:].square().sum(dtype=torch.float64)
        controls = {}
        for arm in ARMS:
            j = order(len(words), arm)
            assert j[:SPECIAL].tolist() == list(range(SPECIAL))
            u = words[SPECIAL:]
            v = rebuilt[j][SPECIAL:]
            cos = nn.functional.cosine_similarity(u, v)
            controls[arm] = dict(
                assignment=digest(net.book.codes[j]),
                mean_cosine=float(cos.mean()),
                unchanged=int((j[SPECIAL:] == torch.arange(SPECIAL, len(words))).sum()),
            )
        save_file(net.state_dict(), str(FILE))
        sig = d.digest(FILE)
        check = Reader(len(words), twelve=True)
        check.load_state_dict(load_file(str(FILE)))
        assert torch.equal(check.book(torch.arange(len(ids))), rebuilt)
        check.extra = nn.ModuleList()
        inventory = check.inventory()
        after = energy(run.gpus)
        cost = guard(start)
        d.save(
            OUT,
            dict(
                bindings=setup,
                size=len(ids),
                original_parameters=total,
                original_word_table=src["embeddings.word_embeddings.weight"].numel(),
                transfer=transfer,
                curve=curve,
                relative_squared_error=float(error / total_norm),
                controls=controls,
                state=sig,
                bytes=FILE.stat().st_size,
                inventory=inventory,
                cost=cost,
                before=before,
                after=after,
            ),
        )


def digest(t):
    from hashlib import sha256

    return sha256(t.numpy().tobytes()).hexdigest()


if __name__ == "__main__":
    main(*sys.argv[1:])
