"""Qwen vision measurements at single-glyph resolution.

Never ask the teacher a question. Stop before spatial merging. All raw
measurements and projected supervision are restricted to training pages.
"""

from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from radial import stream_visual_slots as source
from research.glyph_law.inputs import bounds
from research.printed_questions.prepare import processor
from research.stream_foreign_features import resources
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import addresses as ad

FIRST = "06a28e20df259905fb2b24bf40d3e7a2035e51c0f047bd2a8ea6884515f927ab"
REPORT = ad.PUBLIC / "vision.json"
CACHE = ad.PRIVATE / "vision.i8"
COLUMNS = 32
CAP = 8192
DEPTHS = (12, 18)
SEED = 602903
SCALE = 28
DIM = 64
FILES = (
    "research/glyph_context/tower.py",
    "radial/stream_visual_slots.py",
    "research/glyph_context/addresses.py",
    "research/printed_questions/prepare.py",
    "research/stream_foreign_features.py",
    "research/glyph_law/inputs.py",
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
)


def projections(width=1024):
    rng = torch.Generator().manual_seed(SEED)
    return (
        torch.randint(0, 2, (len(DEPTHS), width, DIM // len(DEPTHS)), generator=rng, dtype=torch.int8)
        * 2
        - 1
    )


def bindings(pin):
    if pin != FIRST:
        raise ValueError("Different original positions")
    return dict(
        addresses=pin,
        release=source.REV,
        assets=source.PIN,
        torch=str(torch.__version__),
        transformers=version("transformers"),
        torchvision=version("torchvision"),
        columns=COLUMNS,
        extraction="bfloat16_single_page_graph",
        capacity=CAP,
        depths=list(DEPTHS),
        scale=SCALE,
        seed=SEED,
        projectors=sha256(projections().numpy()).hexdigest(),
        code={f: sha(f) for f in FILES},
    )


def layout(total):
    """Return exact row-major positions at each pre-merge attention address."""
    if total % COLUMNS or (total // COLUMNS) % 2 or not 64 <= total <= ad.MAX:
        raise ValueError("Require a page of complete row pairs")
    order = torch.arange(total).view(-1, 2, COLUMNS // 2, 2).transpose(1, 2).reshape(-1)
    return order, order.argsort()


def pixels(ink, order):
    """Black ink has value 255 on the input side and -1 at the tower."""
    b, t, n = ink.shape
    if n != 256 or ink.dtype != torch.uint8 or len(order) != t:
        raise ValueError("Expected one byte image per glyph")
    tiles = (255 - ink.index_select(1, order)).float()
    normalized = tiles.sub_(127.5).div_(127.5)
    return normalized.unsqueeze(-2).expand(b, t, 6, n).reshape(b * t, -1)


def grid(ink):
    b, t, _ = ink.shape
    return (
        torch.tensor([[1, t // COLUMNS, COLUMNS]], device=ink.device, dtype=torch.int64)
        .expand(b, -1)
        .contiguous()
    )


def page(ink):
    t = ink.size(0)
    px = ink.view(t // COLUMNS, COLUMNS, 16, 16).transpose(1, 2).reshape(-1, COLUMNS * 16)
    return Image.fromarray((255 - px).cpu().numpy())


def processor_check(proc, ink):
    """Opt out of resizing, including on pages below the default minimum area."""
    result = proc.image_processor(images=[page(ink[0])], do_resize=False, return_tensors="pt")
    expected = result["pixel_values"].float()
    actual = pixels(ink[:1], layout(ink.size(1))[0].to(ink.device)).cpu()
    assert torch.equal(result["image_grid_thw"], grid(ink[:1]).cpu()) and actual.shape == expected.shape
    drift = float((actual - expected).abs().max())
    assert drift < 1e-6 and torch.equal(expected.to(torch.bfloat16), actual.to(torch.bfloat16))
    return drift


def batches(rows):
    bands = ((rows["total"].astype("i4") + 63) // 64) * 64
    for n in sorted(set(map(int, bands)), reverse=True):
        take = CAP // n
        part = np.flatnonzero(bands == n)
        for j in range(0, len(part), take):
            yield part[j : j + take], n


def gather(rows, matrix, width):
    col = np.arange(width)
    live = col[None, :] < rows["total"][:, None]
    at = np.where(live, rows["first"][:, None] + col, 0)
    keys = np.where(live, matrix[at], 0)
    return at[live], live, keys


class Tower:
    """Use the publisher's layers, batching only pages of identical raster geometry."""

    def __init__(self, net, depths=DEPTHS):
        self.net = net
        self.depths = depths
        self.cache = {}
        self.device = next(net.parameters()).device
        self.dtype = next(net.parameters()).dtype
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Freeze visual teacher")
        if (
            net.config.patch_size != 16
            or net.config.spatial_merge_size != 2
            or net.config.temporal_patch_size != 2
        ):
            raise ValueError("Inconsistent glyph size")
        self.sketch = projections(net.config.hidden_size).float().to(self.device)
        if (
            len(depths) != len(self.sketch)
            or max(depths) > len(net.blocks)
            or tuple(sorted(depths)) != depths
        ):
            raise ValueError("Wrong target depths")

    def positions(self, ink):
        width = ink.size(1)
        if width not in self.cache:
            grid1 = grid(ink[:1])
            position = self.net.fast_pos_embed_interpolate(grid1).view(1, width, -1)
            angle = self.net.rot_pos_emb(grid1).view(width, -1)
            phase = torch.cat([angle, angle], -1)
            forward, back = layout(width)
            self.cache[width] = (
                forward.to(ink.device),
                back.to(ink.device),
                position,
                phase.cos(),
                phase.sin(),
            )
        return self.cache[width]

    def forward(self, ink):
        # Equal-width, nonoverlapping SDPA calls. No page can attend to a neighbour.
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

        b, t, _ = ink.shape
        idx, inv, pos, c, s = self.positions(ink)
        x = self.net.patch_embed(pixels(ink, idx).to(self.dtype)).view(b, t, -1) + pos
        measured = []
        for i, block in enumerate(self.net.blocks, 1):
            attention = block.attn
            q, k, v = attention.qkv(block.norm1(x)).view(b, t, 3, attention.num_heads, -1).unbind(2)
            q, k = apply_rotary_pos_emb_vision(q, k, c, s)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            x = x + attention.proj(y.transpose(1, 2).reshape(b, t, -1))
            x = x + block.mlp(block.norm2(x))
            if i in self.depths:
                measured.append(x.index_select(1, inv))
            if i == self.depths[-1]:
                break
        return measured

    def project(self, values):
        return torch.cat(
            [F.normalize(x.float(), dim=-1) @ w for x, w in zip(values, self.sketch, strict=True)], -1
        )

    def original(self, ink):
        idx, inv, *_ = self.positions(ink)
        b, t, _ = ink.shape
        results = []

        def collect(layer, args, result):
            results.append(result.view(b, t, -1).index_select(1, inv))

        hooks = [self.net.blocks[i - 1].register_forward_hook(collect) for i in self.depths]
        try:
            self.net(hidden_states=pixels(ink, idx).to(self.dtype), grid_thw=grid(ink))
        finally:
            for h in hooks:
                h.remove()
        assert len(results) == len(self.depths)
        return results

    def check(self, proc, ink, values):
        drift = processor_check(proc, ink)
        old = self.original(ink[:1])
        layers = []
        for x, y in zip(values, old, strict=True):
            a = x[0].float()
            b = y[0].float()
            cosine = F.cosine_similarity(a, b, dim=-1)
            layers.append(
                dict(
                    minimum=float(cosine.min()),
                    mean=float(cosine.mean()),
                    max_abs=float((a - b).abs().max()),
                )
            )
            if layers[-1]["max_abs"] != 0.0:
                raise ArithmeticError("Single-page capture differs from the original visual block")
            if layers[-1]["minimum"] < 0.99 or layers[-1]["mean"] < 0.999:
                raise ArithmeticError("Tower diverges from actual publisher block")
        return dict(patches=ink.shape[1], batch=len(ink), processor_max_abs=drift, layers=layers)


class SinglePage:
    """Capture one geometry, replay once per page, and copy out before reuse.

    Keeping the GEMM shapes of the unmodified single-image path matters in
    low precision. Group only the host transfer and sign projection.
    """

    def __init__(self, tower, example):
        if not torch.is_inference_mode_enabled() or not example.is_cuda or example.size(0) != 1:
            raise ValueError("One CUDA page in inference mode required")
        self.fixed = example.contiguous().clone()
        worker = torch.cuda.Stream(device=example.device)
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            for _ in range(2):
                tower.forward(self.fixed)
        torch.cuda.current_stream().wait_stream(worker)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=worker):
            self.values = tower.forward(self.fixed)
        self.worker = worker
        self.example = example.shape[1:]

    def __call__(self, pages):
        if pages.shape[1:] != self.example or pages.size(0) == 0 or pages.dtype != self.fixed.dtype:
            raise ValueError("Bad image group")
        out = [x.new_empty((pages.size(0), *x.shape[1:])) for x in self.values]
        for i, image in enumerate(pages):
            self.fixed[0].copy_(image)
            self.graph.replay()
            for group, fresh in zip(out, self.values, strict=True):
                group[i].copy_(fresh[0])
        return out


def quantize(raw, valid):
    v = torch.as_tensor(valid, device=raw.device, dtype=torch.bool)
    z = raw.float() * SCALE
    fixed = z.round().clamp(-127, 127).to(torch.int8)
    delta = (fixed.float() - z).square()
    mask = v.unsqueeze(-1)
    stats = torch.stack(
        [(mask * z.square()).sum(), (mask * delta).sum(), ((z.round().abs() > 127) & mask).sum()]
    )
    torch._assert_async(torch.isfinite(stats).all(), "Nonfinite teacher features")
    return fixed, stats.double()


def authenticated(pin):
    if sha(REPORT) != pin:
        raise ValueError("Need the external visual receipt")
    r = read(REPORT)
    assert r["bindings"] == bindings(FIRST) and sha(CACHE) == r["sha256"]
    assert r["positions"] * DIM == CACHE.stat().st_size
    return r


@torch.inference_mode()
def main(pin):
    if REPORT.exists() or CACHE.exists():
        raise FileExistsError("Keep the original visual pass")
    bounds(20, True)
    start = perf_counter()
    b = bindings(pin)
    pos = ad.certified(pin)
    _, rows = ad.index.certify(ad.INDEX)
    patches, keys, *_ = ad.inputs(pos)
    n = pos["positions"]
    with job(0.78) as run:
        assert run.world == 1 and "4090" in torch.cuda.get_device_name()
        energy0 = energy(run.gpus)
        net = source.VisualSlots.load(device=run.device).visual
        assert sum(p.numel() for p in net.parameters()) == 406957056
        proc = processor()
        layer = Tower(net)
        bank = torch.from_numpy(patches.copy()).to(run.device)
        with CACHE.open("xb") as f:
            f.truncate(n * DIM)
        cache = np.memmap(CACHE, "i1", "r+", shape=(n, DIM))
        flags = np.zeros(len(rows), "u1")
        stats = torch.zeros(3, dtype=torch.float64, device=run.device)
        seen = set()
        single = None
        active_width = None
        tested = []
        total = padded = 0
        clock = perf_counter()
        for i, (part, width) in enumerate(batches(rows), 1):
            at, valid, addresses = gather(rows[part], keys, width)
            assert not flags[part].any() and len(set(part)) == len(part)
            ink = bank[torch.from_numpy(addresses.astype("i4")).to(run.device)]
            if active_width != width:
                single = SinglePage(layer, ink[:1])
                active_width = width
            values = single(ink)
            if width not in seen:
                tested.append(dict(first=int(part[0]), **layer.check(proc, ink, values)))
                if len(part) > 1:
                    tested.append(
                        dict(
                            first=int(part[-1]), **layer.check(proc, ink[-1:], [x[-1:] for x in values])
                        )
                    )
                print("verified", width, len(part), flush=True)
                seen.add(width)
            raw = layer.project(values)
            quantized, stats1 = quantize(raw, valid)
            stats += stats1
            cache[at] = quantized.cpu().numpy()[valid]
            flags[part] = 1
            total += len(at)
            padded += valid.size
            if i % 256 == 0:
                print("vision", i, total, padded, round(perf_counter() - clock, 2), flush=True)
        torch.cuda.synchronize()
        seconds = perf_counter() - clock
        assert flags.all() and total == n
        cache.flush()
        del cache
        power, err, clipped = stats.tolist()
        assert power > 0 and err < 0.05 * power
        end_j = energy(run.gpus)
        digest = sha(CACHE)
        cost = resources(start)
        assert not cost["swap"] and cost["wall_seconds"] < 6000 and cost["allocated"] <= 19 * 2**30
        assert cost["cgroup_peak"] <= 20 * 2**30
        write(
            REPORT,
            dict(
                bindings=b,
                positions=n,
                rows=len(rows),
                padded=padded,
                bytes=CACHE.stat().st_size,
                sha256=digest,
                script_checks=tested,
                clipped=int(clipped),
                relative_square_error=err / power,
                batches=i,
                seconds=seconds,
                board_before=energy0,
                board_after=end_j,
                cost=cost,
            ),
        )
        print("vision terminal", n, digest, sha(REPORT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
