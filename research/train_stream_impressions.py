"""Train whole-impression decisions. A shared image archive fixes all input bytes.

The two fits restore only byte stamps, target image indices and their checksums.
The extractor uses the registered page weights and the original training stream.
"""

from __future__ import annotations

from hashlib import sha256
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from radial.stream_impressions import Images, Sharpen, SIZE
from radial.stream_visual_encoder import Configuration, Painter, GLYPH, pick
from radial.stream_page_fill import receipt as load_painter
from research import reserve_stream_impressions as reserve, stream_visual_pretraining as core
from research.stream_foreign_features import resources
from research.stream_runtime import job
from research.stream_legend import read, write, sha
from research.train_stream_corpus import energy


PUB = reserve.PUB
HOME = reserve.HOME
RECORD = PUB / "preflight.json"
DIRECTORY = HOME / "training"
SOURCE = "00599d9fbd2808e180daa25a6fddaa386bfbe28fc0409efe0e6ec4dee46a3c3f"
HERE = "research/train_stream_impressions.py"
BOUND = (
    HERE,
    "radial/stream_impressions.py",
    "radial/stream_page_fill.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_picture_check.py",
    "research/stream_visual_pretraining.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
    "research/train_stream_corpus.py",
)
STEPS = 16384
PAGES = 16
SITES = PAGES * core.COUNT
START = 1000000
SKIP = 65535
ARN = ("dense", "compact")
N = 2688
DUMP = ("inputs.bin", "labels.bin", "bank.u8", "order.npy")
assert SITES == N
LIMITS = {"check": 1800, "dense": 3600, "compact": 3600}


def inputs():
    if not __debug__ or sha(reserve.RESULT) != SOURCE:
        raise ValueError("Authenticate the prefit sample")
    assert read(reserve.RESULT)["bindings"] == reserve.bind(reserve.RULE)
    return dict(files={p: sha(p) for p in BOUND}, panel=SOURCE)


def schedule(counts):
    blocks = []
    assert len(counts) == 13
    for i, n in enumerate(counts):
        v = 20164 + int(i < 12)
        assert n >= v
        ids = np.random.default_rng(8122811 + i).permutation(n)[:v]
        blocks.append(np.stack((np.full(v, i), ids), 1))
    pairs = np.concatenate(blocks).astype("<u8")
    np.random.default_rng(8122825).shuffle(pairs)
    assert pairs.shape == (PAGES * STEPS, 2) and len(np.unique(pairs, axis=0)) == len(pairs)
    return pairs.reshape(STEPS, PAGES, 2)


def restore_painter(device):
    path, meta = load_painter(reserve.REPLAY)
    model = Painter(Configuration(**meta["configuration"]))
    model.load_state_dict(load_file(str(path)), strict=True)
    assert model.sizes() == meta["sizes"]
    return model.requires_grad_(False).eval().to(device)


def alphabet(views):
    counts = np.fromfile(core.MATERIAL / "fit.counts", dtype="<u8")
    assert len(counts) == core.EDGE + 1
    indices = np.flatnonzero(counts[: core.EDGE])
    keys = torch.tensor(indices, device=views.place)
    ids = views.lookup[keys].long()
    assert len(indices) == 48568 and int(ids.min()) >= 0
    clean = (views.views(ids[None], "print", None)[0, :, 128:] * 255).round().byte()
    bank, positions = Images.compile(clean)
    assert len(bank.tiles) == SIZE
    index = torch.full((core.EMPTY + 1,), SKIP, dtype=torch.long, device=views.place)
    index[keys] = positions
    return bank, index


@torch.inference_mode()
def extract(directory, device):
    start = perf_counter()
    # Initialising the input reader authenticates all original supporting files.
    cfg = reserve.pages.authenticated(reserve.screen.ARCHIVE)
    codec, _ = reserve.pages.lexicon()
    stream = core.Pages(codec, "fit")
    order = schedule([cfg["fit"]["groups"][k]["pages"] for k in reserve.pages.GROUPS])
    np.save(directory / "order.npy", order, allow_pickle=False)
    previous = restore_painter(device)
    # The original interpreter does not participate in creating these samples.
    del previous.names
    views = core.Images.load(device)
    bank, index = alphabet(views)
    bank.tiles.cpu().numpy().tofile(directory / "bank.u8")
    counts = np.zeros(2, dtype=np.int64)
    clipped = 0
    pack_start = perf_counter()
    with (directory / "inputs.bin").open("xb") as ink, (directory / "labels.bin").open(
        "xb"
    ) as labels, torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for k, batch in enumerate(order):
            raw = stream.pull(batch)
            task = core.fetch(views, raw, START + k)
            values = previous.context(task.inputs, task.roles)
            canvas = previous.canvas(pick(values, task.sites))
            image = (canvas * 255).round().byte()
            target = torch.from_numpy(raw.astype(np.int64)).to(device).gather(1, task.sites)
            y = index[target]
            verified = bank.tiles[y.clamp_max(SIZE - 1)]
            truth = (task.ink * 255).round().byte()
            check = (
                torch.all(torch.eq(task.valid, y != SKIP))
                & torch.all(torch.isfinite(canvas))
                & torch.all(image.float() / 255 == canvas)
                & torch.all((verified == truth) | (~task.valid)[..., None])
                & ~torch.any(task.inputs.masked_fill((task.roles == GLYPH)[..., None], 0) != 0)
            )
            if not bool(check):
                raise ValueError("Broken training projection")
            keys = y.cpu().numpy().astype("<u2")
            count = keys != SKIP
            counts[0] += count[:, : core.HIDDEN].sum()
            counts[1] += count[:, core.HIDDEN :].sum()
            if not count.any():
                raise ValueError("No measured stamps")
            clipped += SITES - int(count.sum())
            ink.write(image.cpu().numpy().tobytes())
            labels.write(keys.tobytes())
            if k == 0 or not (k + 1) % 512:
                print("extract", k + 1, round(perf_counter() - pack_start, 3), flush=True)
    assert clipped + counts.sum() == SITES * STEPS
    assert (directory / DUMP[0]).stat().st_size == STEPS * SITES * 256
    assert (directory / DUMP[1]).stat().st_size == STEPS * SITES * 2
    return dict(
        updates=STEPS,
        batch=SITES,
        windows=STEPS * PAGES,
        hidden=int(counts[0]),
        visible=int(counts[1]),
        structural=clipped,
        bank=bank.fingerprint,
        entries=SIZE,
        extraction=perf_counter() - pack_start,
        seconds=perf_counter() - start,
    )


def batches(directory, device, count):
    if not 1 <= count <= STEPS:
        raise ValueError("Invalid training pass")
    with (directory / DUMP[0]).open("rb") as a, (directory / DUMP[1]).open("rb") as b:
        for _ in range(count):
            x = np.fromfile(a, dtype="u1", count=SITES * 256).reshape(SITES, 256)
            y = np.fromfile(b, dtype="<u2", count=SITES).astype(np.int64)
            if len(y) != SITES or not ((y == SKIP) | (y < SIZE)).all() or not (y != SKIP).any():
                raise ValueError("Invalid image address")
            yield torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        if count == STEPS and (a.read(1) or b.read(1)):
            raise ValueError("Training archive has trailing bytes")


def checksum(module):
    h = sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode() + b"\x00")
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rate(i):
    if not 1 <= i <= STEPS:
        raise ValueError("Incorrect update")
    if i <= 512:
        return 0.001 * i / 512
    return 0.0001 + 0.0009 * 0.5 * (1 + math.cos(math.pi * (i - 512) / (STEPS - 512)))


def build(mode, device):
    torch.manual_seed(8122826)
    model = Sharpen(mode).to(device)
    # Vectors (including normalization gains and offsets) have no weight penalty.
    groups = [
        dict(
            params=[v for v in model.parameters() if (v.ndim > 1) == wd],
            weight_decay=0.01 if wd else 0.0,
        )
        for wd in [True, False]
    ]
    opt = torch.optim.AdamW(groups, lr=rate(1), betas=(0.9, 0.95), fused=device.type == "cuda")
    return model, opt


def optimize(directory, mode, device, *, disposable):
    begin = perf_counter()
    model, opt = build(mode, device)
    n = 16 if disposable else STEPS
    initial = checksum(model)
    trunk = checksum(model.features)
    history = []
    interval = 0
    tx = perf_counter()
    for i, (x, y) in enumerate(batches(directory, device, n), 1):
        for group in opt.param_groups:
            group["lr"] = rate(i)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            scores = model(x)
            loss = F.cross_entropy(scores, y, ignore_index=SKIP)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            stats = torch.stack(
                ((y != SKIP).sum(), (scores.argmax(1) == y).sum(), loss.detach(), norm.float())
            )
            interval = interval + stats.double()
        del scores, loss
        if i == n or i % 128 == 0:
            samples, correct, cost, norm = interval.tolist()
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = perf_counter()
            k = 16 if disposable else 128
            if samples <= 0 or not (math.isfinite(cost) and math.isfinite(norm)):
                raise FloatingPointError("Nonfinite training record")
            history.append(
                dict(
                    step=i,
                    lr=rate(i),
                    sites=int(samples),
                    top1=int(correct),
                    mean_nats=cost / k,
                    mean_norm=norm / k,
                    seconds=end - tx,
                )
            )
            if i % 1024 == 0 or i == n:
                print(
                    mode,
                    "disposable" if disposable else "fit",
                    i,
                    round(cost / k, 5),
                    round(correct / samples, 5),
                    round(end - begin, 2),
                    flush=True,
                )
            tx = perf_counter()
            interval = 0
    final = checksum(model)
    assert initial != final and trunk != checksum(model.features)
    assert len(opt.state) == len(list(model.parameters()))
    assert {int(v["step"]) for v in opt.state.values()} == {n}
    for v in opt.state.values():
        assert torch.isfinite(v["exp_avg"]).all() and torch.isfinite(v["exp_avg_sq"]).all()
    for p in model.parameters():
        assert torch.isfinite(p).all()
    result = dict(
        arm=mode,
        discarded=disposable,
        steps=n,
        initial=initial,
        features=trunk,
        terminal=final,
        parameters=model.sizes(),
        sites=sum(x["sites"] for x in history),
        curve=history,
        torch=str(torch.__version__),
        seconds=perf_counter() - begin,
    )
    return (None if disposable else model), result


def files(directory):
    return {
        name: dict(bytes=(directory / name).stat().st_size, sha256=sha(directory / name))
        for name in DUMP
    }


def location(mode):
    if mode not in ARN:
        raise ValueError("Choose one image law")
    return HOME / (mode + ".safetensors"), PUB / ("fit-" + mode + ".json")


def cost(owner, start, mode):
    torch.cuda.synchronize()
    score = resources(start)
    assert score["allocated"] <= 18 * 2**30 and score["cgroup_peak"] <= 15 * 2**30
    assert score["swap"] == 0 and score["wall_seconds"] <= LIMITS[mode]
    return dict(**score, invocation=os.environ.get("INVOCATION_ID"), end=energy(owner.gpus))


def preflight(owner, pin):
    if pin != SOURCE or RECORD.exists() or DIRECTORY.exists():
        raise ValueError("Supply the reserved source pin and an unused destination")
    initial = perf_counter()
    energy0 = energy(owner.gpus)
    bind = inputs()
    HOME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HOME) as tmp:
        folder = Path(tmp) / "shared"
        folder.mkdir()
        archive = extract(folder, owner.device)
        torch.cuda.empty_cache()
        checks = {}
        for mode in ARN:
            none, trial = optimize(folder, mode, owner.device, disposable=True)
            assert none is None
            checks[mode] = trial
        assert checks["compact"]["features"] == checks["dense"]["features"]
        assert checks["compact"]["sites"] == checks["dense"]["sites"]
        report = dict(bindings=bind, archive=archive, files=files(folder), checks=checks, begin=energy0)
        assert inputs() == bind
        report["cost"] = cost(owner, initial, "check")
        folder.rename(DIRECTORY)
        write(RECORD, report)
    print("preflight", sha(RECORD), report["cost"], flush=True)


def archive(pin, verify=True):
    if not pin or sha(RECORD) != pin:
        raise ValueError("Authenticate training marks and resource probes")
    row = read(RECORD)
    assert row["bindings"] == inputs() and row["archive"]["windows"] == PAGES * STEPS
    assert row["archive"]["entries"] == SIZE
    assert all(r["discarded"] and r["steps"] == 16 for r in row["checks"].values())
    if verify:
        assert row["files"] == files(DIRECTORY)
    return row


def fit(owner, mode, pin):
    begin = perf_counter()
    energy0 = energy(owner.gpus)
    weights, result = location(mode)
    if weights.exists() or result.exists():
        raise FileExistsError("Preserve terminal records")
    spec = archive(pin)
    model, training = optimize(DIRECTORY, mode, owner.device, disposable=False)
    for k in ("features", "initial", "parameters"):
        assert training[k] == spec["checks"][mode][k]
    assert training["sites"] == spec["archive"]["hidden"] + spec["archive"]["visible"]
    with TemporaryDirectory(dir=HOME) as tmp:
        dest = Path(tmp) / weights.name
        save_file(model.state_dict(), str(dest))
        check = Sharpen(mode)
        check.load_state_dict(load_file(str(dest)), strict=True)
        assert checksum(check) == training["terminal"]
        assert archive(pin) == spec
        info = dict(
            preflight=pin,
            training=training,
            weights=sha(dest),
            bytes=dest.stat().st_size,
            begin=energy0,
            cost=cost(owner, begin, mode),
        )
        dest.rename(weights)
        write(result, info)
    print(mode, sha(result), info["weights"], info["cost"], flush=True)


def restore(mode, pin, device):
    weights, record = location(mode)
    if not pin or sha(record) != pin:
        raise ValueError("Authenticate the final image model")
    report = read(record)
    t = report["training"]
    if t["arm"] != mode or t["steps"] != STEPS or t["discarded"] or sha(weights) != report["weights"]:
        raise ValueError("Wrong arm or checkpoint")
    model = Sharpen(mode)
    model.load_state_dict(load_file(str(weights)), strict=True)
    assert checksum(model) == t["terminal"] and model.sizes() == t["parameters"]
    return model.requires_grad_(False).eval().to(device), report


def main(mode, pin):
    if mode not in LIMITS:
        raise ValueError("Expected check, dense or compact")
    with job(0.73) as owner:
        if mode == "check":
            preflight(owner, pin)
        else:
            fit(owner, mode, pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
