"""Freeze outputs before joining any target identities or opening a grader."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys
from zipfile import ZipFile, ZipInfo

import torch
import numpy as np

from radial.stream_visual_encoder import GLYPH, TURN, MASK, PAD, pick
from radial.stream_scalar import RADIX, modes
from radial.stream_picture_check import pack, unpack, Dictionary
from radial.stream_impressions import Images, AREA, BASE, SIZE
from research import train_stream_impressions as training
from research import reserve_stream_impressions as selection
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_foreign_features import resources

HERE = "research/emit_stream_impressions.py"
INPUT = selection.HOME / "predictions"
FREEZE = selection.PUB / "freeze.json"
NPZ = "readings.npz"
ART = "drawings.zip"
SCORES = ("dense", "compact", "frozen")
ARMS = ("raw", "nearest", "frozen", "dense", "compact")
FILES = (NPZ, ART, "prototypes.i16") + tuple(s + ".bin" for s in SCORES)
SLOTS = 16
CHUNK = 128
SHAPES = dict(dense=SIZE, compact=4 * BASE, frozen=sum(RADIX))
VIEWS = ("hidden", "visible")


def bindings(pins):
    preflight = None
    assert __debug__ and set(pins) == set(training.ARN)
    for mode, digest in pins.items():
        path, receipt = training.location(mode)
        if not digest or sha(receipt) != digest:
            raise ValueError("Supply both external weight receipts")
        data = read(receipt)
        assert data["weights"] == sha(path)
        preflight = preflight or data["preflight"]
        assert data["preflight"] == preflight and data["training"]["arm"] == mode
    archive = training.archive(preflight, False)
    bank = training.DIRECTORY / "bank.u8"
    assert archive["files"][bank.name]["sha256"] == sha(bank)
    return dict(
        script=sha(HERE),
        pins=pins,
        archive=preflight,
        bank=sha(bank),
        panel=training.SOURCE,
        parent=selection.FIT,
        source=archive["bindings"],
        readout=sha("radial/stream_scalar.py"),
    )


def fetch_bank(device):
    data = np.fromfile(training.DIRECTORY / "bank.u8", dtype=np.uint8).reshape(SIZE, AREA)
    return Images(torch.from_numpy(data).to(device))


def keys(panel, images):
    """Convert entire source into measured fields, with no length padding in attention."""
    for item, text in panel:
        value = torch.tensor([list(map(ord, text))], device=images.place)
        idx = images.lookup[value].long()
        assert int(idx.min()) >= 0
        source = images.views(idx, "print", None)[0]
        positions = torch.tensor(item["holes"], device=images.place)
        assert len(positions) == SLOTS and len(text) == item["cells"]
        yield item["index"], source, positions


def input_arrays(source, sites, hidden, *, override=None):
    n = len(source)
    assert source.ndim == 2 and source.shape[1] == 384 and source.is_floating_point()
    padded = (n + 2 + 3) // 4 * 4
    values = torch.zeros((1, padded, 384), device=source.device)
    flags = torch.full((1, padded), PAD, device=source.device, dtype=torch.long)
    flags[0, 0] = flags[0, n + 1] = TURN
    flags[0, 1 : n + 1] = GLYPH
    values[0, 1 : n + 1] = source
    if hidden:
        if override is not None:
            values[0, sites + 1] = override
        values[0, sites + 1] = 0
        flags[0, sites + 1] = MASK
    return values, flags, (sites + 1)[None]


def produce(model, source, sites, hidden):
    whole, flags, slots = input_arrays(source, sites, hidden)
    if hidden:
        altered = input_arrays(source, sites, hidden, override=-9.0)
        assert all(torch.equal(a, b) for a, b in zip((whole, flags, slots), altered, strict=True))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=source.is_cuda):
        state = model.context(whole, flags)
        drawing = model.canvas(pick(state, slots))
    assert torch.isfinite(drawing).all() and torch.equal(
        (drawing * 255).round().byte().float() / 255, drawing
    )
    return (drawing[0] * 255).round().byte()


def record(pixels, arm, ids, archive):
    """Only bytes reopened from the on-disk strip may pass to a classifier."""
    made = []
    assert pixels.shape == (len(ids) * 2 * SLOTS, AREA)
    for i, row in enumerate(pixels.reshape(len(ids), 2, SLOTS, AREA)):
        name = f"{arm}/{ids[i]}.png"
        archive.writestr(ZipInfo(name), pack(row))
        loaded = unpack(archive.read(name))
        assert torch.equal(row, loaded)
        made.append(loaded)
    return torch.cat(made).reshape(-1, AREA)


def prototype(net, tiles):
    scores = torch.cat([net(x.float() * (1 / 255.0)) for x in tiles.split(512)])
    assert scores.shape == (len(tiles), sum(RADIX)) and torch.isfinite(scores).all()
    return modes(scores)[0]


def selected(scores, index, widths):
    """Scores at clean impression coordinates, no inverse Unicode map."""
    parts = scores.split(widths, -1)
    if len(parts) != index.shape[1]:
        raise ValueError("Inconsistent coordinates")
    v = parts[0].index_select(1, index[:, 0])
    for i, part in enumerate(parts[1:], 1):
        v = v + part.index_select(1, index[:, i])
    return v


def law(k, net, x, coordinates=None):
    if k == "frozen":
        z = net(x.float() * (1 / 255.0))
        return z, selected(z, coordinates, RADIX)
    raw = net.head(net.features(x.float() * (1 / 255.0))).float()
    return raw, raw if k == "dense" else selected(raw, net.code, [BASE] * 4)


def hard_margin(values, code, ids):
    # Integer coordinates are disjoint within a head. FP64 margins are only
    # recorded as diagnostics. Every decision is made by full enumeration.
    z = values.double().view(-1, 4, BASE)
    which = code.index_select(0, ids)
    local = z.topk(2, dim=-1)
    runner = torch.where(local.indices[..., 0] == which, local.values[..., 1], local.values[..., 0])
    advantage = z.gather(2, which[..., None])[..., 0] - runner
    return advantage.sum(-1) - advantage.amax(-1).clamp_min(0)


def rank(name, net, pixels, tiles, coords, folder):
    n = len(pixels)
    vals = defaultdict(list)
    dev = tiles.device
    with (folder / (name + ".bin")).open("xb") as out:
        for part in pixels.split(CHUNK):
            raw, scores = law(name, net, part.to(dev), coords)
            assert raw.shape == (len(part), SHAPES[name]) and scores.shape == (len(part), SIZE)
            assert torch.isfinite(scores).all()
            peak, choice = scores.max(-1)
            vals["address"].append(choice.cpu().int())
            vals["tie"].append((scores == peak[:, None]).sum(1).cpu().int())
            logp = peak - torch.logsumexp(scores, 1)
            vals["logp"].append(logp.cpu())
            if name == "compact":
                vals["margin"].append(hard_margin(raw, net.code, choice).cpu())
                assert torch.equal(scores, net(part.to(dev)))
            out.write(raw.cpu().numpy().astype("<f4", copy=False).tobytes())
    assert (folder / (name + ".bin")).stat().st_size == n * 4 * SHAPES[name]
    summary = {k: torch.cat(v) for k, v in vals.items()}
    return tiles.index_select(0, summary["address"].long().to(dev)).cpu(), summary


def measurements(net, result, device):
    pred = []
    logs = []
    for x in result.split(512):
        d, p = modes(net(x.to(device).float() * (1 / 255.0)))
        pred.append(d.cpu().short())
        logs.append(p.cpu())
    return dict(symbols=torch.cat(pred), confidence=torch.cat(logs))


def wall():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def write_outputs(owner, folder, pins):
    start = wall()
    device = owner.device
    images = training.core.Images.load(device)
    original = training.restore_painter(device)
    tiles = fetch_bank(device).tiles
    observer = Dictionary(tiles)
    coords = prototype(original.names, tiles).contiguous()
    coords.cpu().numpy().astype("<i2").tofile(folder / "prototypes.i16")
    models = {k: training.restore(k, v, device)[0] for k, v in pins.items()}
    ids = []
    results = {}
    timing = {"load": wall() - start}
    p = wall()
    stamps = []
    for idx, observations, holes in keys(selection.open_panel(training.SOURCE), images):
        ids.append(idx)
        for hide in (True, False):
            stamps.append(produce(original, observations, holes, hide).cpu())
        if not len(ids) % 128:
            print("page", len(ids), round(perf_counter() - start, 2), flush=True)
    timing["page"] = wall() - p
    with ZipFile(folder / ART, "x") as archive:
        raw = record(torch.cat(stamps), "raw", ids, archive)
        for k in ARMS:
            print(k, round(perf_counter() - start, 2), flush=True)
            p = wall()
            if k == "raw":
                answers, fields = raw, {}
            elif k == "nearest":
                ref = observer.nearest(raw.to(device))
                fields = dict(
                    address=ref.index.cpu().int(), tie=ref.ties.cpu().int(), d2=ref.distance.cpu().int()
                )
                answers = tiles.index_select(0, ref.index).cpu()
            else:
                head = original.names if k == "frozen" else models[k]
                answers, fields = rank(k, head, raw, tiles, coords, folder)
            timing[k] = wall() - p
            if k != "raw":
                answers = record(answers, k, ids, archive)
            fields.update(measurements(original.names, answers, device))
            for label, tensor in fields.items():
                a = tensor.numpy()
                assert np.isfinite(a).all()
                results[k + "_" + label] = a.reshape((len(ids), 2, SLOTS) + a.shape[1:])
    np.savez(folder / NPZ, ids=np.asarray(ids, dtype="<u4"), **results)
    return dict(
        timing=timing,
        rows=len(ids),
        stamps=len(raw),
        different_prototypes=len(torch.unique(coords, dim=0)),
    )


def files(folder):
    assert {p.name for p in folder.iterdir()} == set(FILES)
    return {p: dict(sha256=sha(folder / p), size=(folder / p).stat().st_size) for p in FILES}


def authenticate(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Supply the sealed output digest")
    data = read(FREEZE)
    assert data["bindings"] == bindings(data["bindings"]["pins"])
    assert data["files"] == files(INPUT)
    return data


def main(dense, compact):
    with job(0.73) as owner:
        t = perf_counter()
        energy0 = energy(owner.gpus)
        pins = dict(dense=dense, compact=compact)
        b = bindings(pins)
        if INPUT.exists() or FREEZE.exists():
            raise FileExistsError("Refuse to overwrite predictions")
        with TemporaryDirectory(dir=selection.HOME) as tmp:
            folder = Path(tmp) / "emissions"
            folder.mkdir()
            result = write_outputs(owner, folder, pins)
            assert b == bindings(pins)
            report = dict(
                bindings=b,
                files=files(folder),
                output=result,
                begin=energy0,
                end=energy(owner.gpus),
                cost=resources(t),
            )
            assert not report["cost"]["swap"] and report["cost"]["wall_seconds"] <= 1800
            assert (
                report["cost"]["allocated"] <= 18 * 2**30 and report["cost"]["cgroup_peak"] <= 15 * 2**30
            )
            folder.rename(INPUT)
            write(FREEZE, report)
        print(sha(FREEZE), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
