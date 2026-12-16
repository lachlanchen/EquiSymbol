"""Single teacher pass over the unaltered training questions and passages.

Extract two causal prefix states. No language answer head, generation,
visual tower, reference strings or evaluation inputs. Only the reduced
block states and the indexing information survive in the private cache.
"""

from __future__ import annotations

from hashlib import sha256
import importlib.metadata
from time import perf_counter
import sys

import numpy as np
import torch
import torch.nn.functional as F

from radial.stream_dialogue_language import language_only
from research.glyph_law.inputs import bounds
from research.stream_foreign_features import resources
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import index


DEPTHS = (8, 18)
SEED = 602889
PART = 64
DIM = 2 * PART
BLOCK = 8192
QUANTUM = 28
FILE = index.PRIVATE / "teacher.i8"
REPORT = index.PUBLIC / "teacher.json"
SCRIPTS = (
    "research/pooled_reader/teacher.py",
    "radial/stream_dialogue_language.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
    "research/glyph_law/inputs.py",
    "research/train_stream_corpus.py",
)


def projectors(width=2048):
    rng = torch.Generator().manual_seed(SEED)
    return torch.randint(0, 2, (2, width, PART), generator=rng, dtype=torch.int8) * 2 - 1


def contract(pin):
    spec = read(index.ASSETS)["base"]
    assert index.REV == spec["revision"]
    return dict(
        alignment=pin,
        program={s: sha(s) for s in SCRIPTS},
        teacher=index.PIN,
        language=next(r["sha256"] for r in spec["files"] if r["file"] == "model.safetensors"),
        transformers=importlib.metadata.version("transformers"),
        torch=str(torch.__version__),
        seed=SEED,
        depth=list(DEPTHS),
        size=DIM,
        capacity=BLOCK,
        scale=QUANTUM,
        signs=sha256(projectors().numpy().tobytes()).hexdigest(),
    )


def batches(rows):
    """Buckets have similar real lengths. A right pad cannot alter a causal prefix."""
    order = np.argsort(-rows["length"].astype("i8"), kind="stable")
    i = 0
    while i < len(rows):
        n = int(rows["length"][order[i]])
        assert 1 <= n <= BLOCK
        part = order[i : i + min(BLOCK // n, 128)]
        yield part, n
        i += len(part)


def page(rows, order, width, ids):
    starts = rows["base"][order].astype("i8")
    sizes = rows["length"][order].astype("i8")
    col = np.arange(width, dtype="i8")
    good = col[None, :] < sizes[:, None]
    place = starts[:, None] + col
    calls = np.zeros((len(order), width), dtype="i8")
    at = place[good]
    calls[good] = ids[at]
    return at, good, calls


def sketch(h, signs):
    """Remove a common offset and limit leverage of atypical coordinates."""
    raw = F.layer_norm(h.float(), (h.size(-1),)).clamp(-5, 5)
    values = F.normalize(raw, dim=-1) @ signs
    return values


class Prefix:
    def __init__(self, model):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the language teacher")
        self.full = sum(p.numel() for p in model.parameters())
        self.blocks = len(model.layers)
        assert self.blocks >= max(DEPTHS)
        # Truncate AFTER the last captured layer. Use identical prefix
        # computation including the model's original rotary frequencies.
        del model.layers[max(DEPTHS) :]
        self.model = model
        self.live = sum(p.numel() for p in model.parameters())
        self.device = next(model.parameters()).device
        self.signs = projectors(model.config.hidden_size).to(device=self.device, dtype=torch.float32)
        self.taps = {}
        self.handles = []
        for i, j in enumerate(DEPTHS):

            def hook(module, inputs, x, i=i):
                if i in self.taps or x.ndim != 3:
                    raise RuntimeError("Unexpected number of hidden-state visits")
                self.taps[i] = sketch(x, self.signs[i])

            self.handles.append(model.layers[j - 1].register_forward_hook(hook))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @torch.inference_mode()
    def __call__(self, input_ids):
        self.taps.clear()
        self.model(input_ids=input_ids, use_cache=False)
        assert set(self.taps) == {0, 1}
        return torch.cat([self.taps[0], self.taps[1]], -1)


def quantize(y):
    return torch.round(y * QUANTUM).clamp(-127, 127).to(torch.int8)


def inspect(values, positions):
    output = quantize(values)
    fx = torch.as_tensor(positions, device=values.device)
    r = (values - output.float() / QUANTUM).square().sum(-1)
    v = values.square().sum(-1)
    clipped = ((values * QUANTUM).abs() > 127.5).sum(-1)
    measure = torch.stack((v[fx].double().sum(), r[fx].double().sum(), clipped[fx].double().sum()))
    torch._assert_async(torch.isfinite(measure).all(), "Non-finite teacher measurement")
    return output, measure


def certify(pin, alignment):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Original projection receipt required")
    r = read(REPORT)
    assert r["bindings"] == contract(alignment) and r["file"] == str(FILE)
    assert sha(FILE) == r["sha256"] and r["tokens"] * DIM == FILE.stat().st_size
    return r


@torch.inference_mode()
def main(pin):
    if REPORT.exists() or FILE.exists():
        raise FileExistsError("Preserve the original projection")
    bounds(20, True)
    start = perf_counter()
    alignment, rows = index.certify(pin)
    spec = contract(pin)
    n = alignment["pieces"]
    ids = np.fromfile(index.DIRECTORY / "pieces", "<u4")
    assert len(ids) == n
    with job(0.78) as run:
        assert run.world == 1 and "4090" in torch.cuda.get_device_name()
        start_j = energy(run.gpus)
        model = language_only(device=run.device)
        assert model.config.hidden_size == 2048 and len(model.layers) == 28
        net = Prefix(model)
        print("teacher", net.full, net.live, n, flush=True)
        with FILE.open("xb") as out:
            out.truncate(n * DIM)
        cache = np.memmap(FILE, "i1", "r+", shape=(n, DIM))
        byrow = np.zeros(len(rows), dtype="u1")
        stats = torch.zeros(3, dtype=torch.float64, device=run.device)
        probes = []
        total = padded = 0
        clock = perf_counter()
        for i, (order, width) in enumerate(batches(rows), 1):
            places, valid, calls = page(rows, order, width, ids)
            assert not byrow[order].any() and len(set(order)) == len(order)
            actual = torch.from_numpy(calls).to(run.device)
            states = net(actual)
            direct, st = inspect(states, valid)
            stats += st
            if i == 1:
                # End the same prefix early. Changes at and after this
                # cut cannot be needed to reconstruct earlier teaching states.
                end = min(int(rows[order[0]]["nq"]), width)
                assert end
                alone = net(actual[:1, :end])
                ref = states[:1, :end]
                sim = F.cosine_similarity(alone, ref, dim=-1)
                probes.append(
                    dict(
                        tokens=end,
                        min_cosine=float(sim.min()),
                        mean_cosine=float(sim.mean()),
                        max_abs=float((ref - alone).abs().max()),
                    )
                )
                assert probes[-1]["mean_cosine"] > 0.97
            cache[places] = direct.cpu().numpy()[valid]
            byrow[order] = 1
            total += len(places)
            padded += valid.size
            if i % 128 == 0:
                print(
                    "project", i, int(byrow.sum()), total, round(perf_counter() - clock, 1), flush=True
                )
        net.close()
        torch.cuda.synchronize()
        seconds = perf_counter() - clock
        assert byrow.all() and total == n
        cache.flush()
        del cache
        norm2, noise2, clipped = stats.tolist()
        assert norm2 > 0 and noise2 < 0.05 * norm2
        j = energy(run.gpus)
        digest = sha(FILE)
        cost = resources(start)
        assert not cost["swap"] and cost["wall_seconds"] < 9000 and cost["allocated"] <= 19 * 2**30
        assert cost["cgroup_peak"] <= 20 * 2**30
        write(
            REPORT,
            dict(
                bindings=spec,
                file=str(FILE),
                sha256=digest,
                bytes=FILE.stat().st_size,
                rows=len(rows),
                tokens=n,
                padded=padded,
                batches=i,
                prefix_check=probes,
                clipped_coordinates=int(clipped),
                relative_square_error=noise2 / norm2,
                text_parameters=net.full,
                prefix_parameters=net.live,
                seconds=seconds,
                board_before=start_j,
                board_after=j,
                cost=cost,
            ),
        )
        print("teacher terminal", total, digest, sha(REPORT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
