"""Freeze camera observations and a training-only visual target on a single GPU."""

from __future__ import annotations
from pathlib import Path
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_reading_pixels import coarse
from radial.stream_reading_layer import CENTRAL, FEATURES
from radial.stream_typebank import Matcher, embed
from radial.stream_visual_slots import VisualSlots, REV, PIN
from research.prepare_stream_reading_layer import OLD, LOCAL, PUBLIC, TYPE, FILES, DEV
from research.paint_stream_reading_layer import FOLDER, verify_plates
from research.stream_legend import ROOT, EVIDENCE, sha, read, write
from research.stream_runtime import job
from research.stream_foreign_features import resources

PLATES = "49cc9977112cbca6a262332f6601f216b73db9b1cdc6b86580b35989f12ee2d3"
PROTOCOL = "a24ab1301dfb1dfb666340835e9a0887cb5508ae6030811ea794cf9ff79ced73"
EYE = "b00e8e63379ea75fd65d0199ad44e24e09a35af2b9e13c2bf30bbbffe7e25325"
EYECARD = EVIDENCE / OLD / "adaptation/fit.json"
WEIGHT = ROOT / OLD / "adaptation/reader.safetensors"
FEATURES_DIR = LOCAL / "observations"
METHOD = PUBLIC / "method.md"
FILE = PUBLIC / "features.json"
HERE = "research/observe_stream_reading_layer.py"
SEED = 635306
FORMS = 4


def deps():
    return {
        s: sha(s)
        for s in [
            HERE,
            "radial/stream_reading_pixels.py",
            "radial/stream_reading_layer.py",
            "radial/stream_typebank.py",
            "radial/stream_visual_slots.py",
            "research/stream_runtime.py",
            "research/stream_foreign_features.py",
        ]
    }


def verify(pin):
    if not __debug__ or sha(FILE) != pin:
        raise ValueError("Missing terminal observations")
    record = read(FILE)
    assert record["plates"] == PLATES and record["method"] == PROTOCOL == sha(METHOD)
    verify_plates(PLATES)
    assert record["bindings"] == deps() and record["eye"] == EYE == sha(EYECARD)
    assert sha(WEIGHT) == read(EYECARD)["weights"]
    assert all(sha(FEATURES_DIR / k) == v for k, v in record["files"].items())
    return record


def eye():
    if sha(EYECARD) != EYE:
        raise ValueError("Unknown Hán-Nôm model")
    return Matcher.restore(WEIGHT, read(EYECARD)["weights"]).net.eval().requires_grad_(False)


def pack(net, raw):
    """Same byte plane and central embedding as the query path."""
    middle = embed(net, raw[:, 1].copy())
    small = torch.from_numpy(coarse(raw[:, 0])).reshape(len(raw), -1).float() / 255.0
    return torch.cat((middle, small), dim=-1).half()


def alter(raw, view, dev, rng):
    """Make a physical observation before embedding, including a tight field."""
    if view == 0:
        return raw
    z = torch.from_numpy(raw).to(dev, torch.float32)
    n = len(raw)
    shape = (n, 2, 48, 48)
    x = torch.rand((n, 8), device=dev, generator=rng) * 2 - 1
    w = torch.zeros((n, 2, 3), device=dev)
    w[:, 0, 0] = 1.0 + 0.12 * x[:, 0]
    w[:, 1, 1] = 1.0 + 0.10 * x[:, 1]
    w[:, 0, 1] = 0.09 * x[:, 2]
    w[:, 1, 0] = 0.025 * x[:, 3]
    w[:, 0, 2:] = 0.08 * x[:, 4:5]
    w[:, 1, 2:] = 0.08 * x[:, 5:6]
    if view == 2:
        z[:, 0] = z[:, 1]
    elif view == 3:
        w[:, 0, 0] += 0.18
        w[:, 1, 1] += 0.12
        z = F.interpolate(F.interpolate(z, 26, mode="area"), 48, mode="bilinear", align_corners=False)
    grid = F.affine_grid(w, shape, align_corners=False)
    out = F.grid_sample(z, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    out = out * (1 + 0.19 * x[:, 6].view(-1, 1, 1, 1))
    if view == 3:
        blurred = F.avg_pool2d(out, 3, stride=1, padding=1)
        out += 0.6 * (out - blurred) + torch.randn(shape, device=dev, generator=rng) * 3
    return out.round().clamp_(0, 255).byte().cpu().numpy()


def contacts(ink):
    """At (i,j) in an eight by eight sheet, put exactly one 32 px observation."""
    n = len(ink)
    if ink.ndim != 3 or ink.shape[1:] != (48, 48) or n % 64:
        raise ValueError("Need complete 8 by 8 contacts")
    tile = F.interpolate(ink.float()[:, None], 32, mode="area").squeeze(1)
    z = (255 - tile.round().clamp(0, 255)) * (1 / 255.0)
    z = z.sub_(0.5).mul_(2).reshape(n, 2, 16, 2, 16).permute(0, 1, 3, 2, 4)
    pixels = z[:, :, :, None, None, :, :].expand(n, 2, 2, 3, 2, 16, 16).reshape(-1, 1536)
    return pixels, torch.tensor([[1, 16, 16]] * (n // 64), device=ink.device, dtype=torch.long)


@torch.inference_mode()
def transfer(raw, labels, nletters, dev):
    """Each sheet contains an anonymous, shuffled mix of fonts and scripts."""
    from transformers.models.qwen3_vl import modeling_qwen3_vl as impl

    start = perf_counter()
    vision = VisualSlots.load(device=dev)
    assert vision.visual.config.deepstack_visual_indexes[0] == 5
    order = np.random.Generator(np.random.PCG64(SEED + 901)).permutation(len(raw))
    dummy = (-len(order)) % 64
    placements = np.concatenate([order, order[:dummy]])
    gen = torch.Generator().manual_seed(SEED + 902)
    projection = torch.randn((2048, CENTRAL), generator=gen)
    projection = torch.linalg.qr(projection, mode="reduced").Q
    projected = torch.empty((len(placements), CENTRAL))
    reducer = projection.to(dev)
    for i in range(0, len(placements), 512):
        ids = placements[i : i + 512]
        inputs = contacts(torch.from_numpy(raw[ids]).to(dev))
        _, deep = vision.features(*inputs)
        projected[i : i + len(ids)] = (deep[0].float() @ reducer).cpu()
        if i % 16384 == 0:
            print("contacts", i, len(placements), round(perf_counter() - start, 3), flush=True)
    # Projection and global centring commute. Padded cells are never targets.
    y = projected[: len(order)]
    y.sub_(y.mean(0))
    y = F.normalize(y, dim=1)
    totals = torch.zeros((nletters, CENTRAL))
    totals.index_add_(0, labels[order], y)
    assert totals.isfinite().all() and totals.norm(dim=-1).min() > 1e-5
    info = dict(
        revision=REV,
        files=PIN,
        implementation=sha(impl.__file__),
        parameters=sum(p.numel() for p in vision.parameters()),
        selected_block=6,
        placements=len(placements),
        pad=dummy,
        count=len(order),
        permutation=sha256(order.astype("<u4").tobytes()).hexdigest(),
        projection=sha256(projection.numpy().astype("<f4").tobytes()).hexdigest(),
        seconds=perf_counter() - start,
    )
    return F.normalize(totals, dim=1).half().contiguous(), info


def lookup(records, size):
    # Resolve every unavailable typeface by cycling through the training faces.
    mapping = torch.full((len(records), size), -1, dtype=torch.int32)
    start = 0
    for i, ids in enumerate(records):
        mapping[i, ids] = torch.arange(start, start + len(ids), dtype=torch.int32)
        start += len(ids)
    for t in range(1, len(records)):
        source = mapping.roll(-1, 0)
        mapping = torch.where(mapping < 0, source, mapping)
    assert int(mapping.min()) >= 0 and int(mapping.max()) == start - 1
    assert torch.equal(torch.cat(records)[mapping.long()], torch.arange(size).expand(len(records), size))
    return mapping


def render(encode, book, dest, dev):
    start = perf_counter()
    n = len((FILES / "alphabet.txt").read_text())
    assert n == 34840
    rng = torch.Generator(device=dev).manual_seed(SEED)
    rows = book["fit_images"]
    x = torch.empty((FORMS, rows, FEATURES), dtype=torch.float16)
    contact = np.empty((rows, 48, 48), np.uint8)
    ids = []
    off = 0
    for name, *_ in TYPE:
        with np.load(FOLDER / (name + ".npz"), allow_pickle=False) as part:
            r = part["pixels"]
            ix = torch.from_numpy(part["indices"].astype("i8"))
        assert len(r) == len(ix) == book["drawings"][name]
        ids.append(ix)
        for first in range(0, len(ix), 1024):
            raw = r[first : first + 1024]
            target = slice(off + first, off + first + len(raw))
            contact[target] = raw[:, 0]
            for view in range(FORMS):
                x[view, target] = pack(encode, alter(raw, view, dev, rng))
        off += len(ix)
        print("own", name, off, round(perf_counter() - start, 2), flush=True)
    assert off == rows and x.isfinite().all()
    mapping = lookup(ids, n)
    labels = torch.cat(ids)
    full = x[0, :, :CENTRAL].float()
    bank = torch.zeros(n, CENTRAL)
    bank.index_add_(0, labels, full)
    assert bank.norm(dim=1).min() > 1.0e-5
    bank = F.normalize(bank, dim=1)
    name = DEV[0]
    with np.load(FOLDER / (name + ".npz"), allow_pickle=False) as other:
        dev_inputs = pack(encode, other["pixels"])
        dev_ids = torch.from_numpy(other["indices"]).to(torch.long)
    assert len(dev_ids) == len(dev_inputs) == book["dev_images"]
    save_file(dict(style=mapping, frozen=x), str(dest / "fit.safetensors"))
    save_file(dict(indices=dev_ids, measurements=dev_inputs), str(dest / "dev.safetensors"))
    save_file(dict(keys=bank.half()), str(dest / "reference.safetensors"))
    camera = dict(
        rows=rows,
        forms=FORMS,
        alphabet=n,
        shape=list(x.shape),
        dev=len(dev_ids),
        parameters=sum(p.numel() for p in encode.parameters()),
        seconds=perf_counter() - start,
    )
    del x, dev_inputs, full
    visual, info = transfer(contact, labels, n, dev)
    save_file(dict(visual=visual), str(dest / "vision.safetensors"))
    return camera, info


def main(plates, protocol, eye_pin):
    start = perf_counter()
    if (
        (plates, protocol, eye_pin) != (PLATES, PROTOCOL, EYE)
        or sha(METHOD) != protocol
        or FILE.exists()
        or FEATURES_DIR.exists()
    ):
        raise ValueError("Unexpected inputs or an existing feature table")
    book = verify_plates(plates)
    inputs = deps()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with job(0.79) as run, TemporaryDirectory(dir=LOCAL) as temporary:
        if run.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Use one 4090")
        dest = Path(temporary)
        net = eye().to(run.device)
        camera, mentor = render(net, book, dest, run.device)
        files = {f.name: sha(f) for f in sorted(dest.iterdir())}
        assert verify_plates(plates) == book and sha(METHOD) == protocol and deps() == inputs
        assert sha(EYECARD) == EYE and sha(WEIGHT) == read(EYECARD)["weights"]
        cost = resources(start)
        assert (
            cost["allocated"] <= 21 * 2**30
            and cost["wall_seconds"] <= 10800
            and cost["cgroup_peak"] <= 20 * 2**30
            and not cost["swap"]
        )
        result = dict(
            plates=plates,
            method=protocol,
            eye=eye_pin,
            seed=SEED,
            bindings=inputs,
            files=files,
            camera=camera,
            mentor=mentor,
            cost=cost,
        )
        dest.rename(FEATURES_DIR)
        write(FILE, result)
        print("sealed", sha(FILE), camera, mentor, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
