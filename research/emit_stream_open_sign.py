"""Produce typed optical states, image-only comparisons and all support banks before scoring."""

from __future__ import annotations
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file

from research import prepare_stream_open_sign as field
from research import train_stream_open_sign as fit
from research.stream_open_sign_data import OUT, LOCAL, TARGET, sha, write, read, verify
from radial.stream_open_sign import Eye, pack, decode, unit
from radial.glyph_sign import outline

ORIGINAL = "1c90ae177b8972c8031543cb7c396e9f515fd0880a6999a11a3c488a269c8a09"
PHASES = ("initial", "deployment", "test")
MODES = {"initial": fit.ARMS[:2], "deployment": ("all",), "test": fit.ARMS}
SHOTS = (1, 5)
BASE = LOCAL / "bank.npz"
FIRST = OUT / "choice.json"
CAL = OUT / "calibration.json"
INFERENCE = "research/emit_stream_open_sign.py"


def seal(phase):
    if phase not in PHASES:
        raise ValueError("Invalid stage")
    return OUT / (phase + "-states.json")


def groups(novel):
    ids = np.flatnonzero(novel)
    if len(ids) < 16:
        raise ValueError("Insufficient identity count")
    chunks = [ids[i : i + 32] for i in range(0, len(ids), 32)]
    if len(chunks[-1]) < 16:
        chunks[-2:] = np.array_split(np.concatenate(chunks[-2:]), 2)
    assert np.array_equal(np.concatenate(chunks), ids)
    return chunks


def row_indices(bank, k):
    offsets = bank["offsets"]
    slots = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    ordinal = np.arange(len(slots)) - offsets[slots]
    accept = (~bank["novel"][slots]) | (ordinal < k)
    return bank["items"][accept], slots[accept]


def centers(features, bank, k):
    ids, slots = row_indices(bank, k)
    start = np.flatnonzero(np.r_[True, slots[1:] != slots[:-1]])
    assert np.array_equal(slots[start], np.arange(len(bank["classes"])))
    return np.add.reduceat(unit(features[ids]), start, axis=0, dtype=np.float64).astype(np.float32)


def export(arm, x, bank, files):
    order = "full" if arm == "all" else "partial"
    t = perf_counter()
    target = LOCAL / (arm + "-dictionary.npz")
    versions = (len(x),) if arm == "all" else (5, 1)
    tables = {}
    costs = {}
    mask = bank["novel"]
    for k in versions:
        name = "full" if arm == "all" else str(k)
        total = centers(x, bank, k)
        q = unit(total)
        digits = tables["packed5"].copy() if k == 1 else pack(total)
        if k == 1:
            digits[mask] = pack(total[mask])
            assert np.array_equal(q[~mask], tables["plain5"][~mask])
        compressed = decode(digits)
        tables["plain" + name] = q
        tables["packed" + name] = digits
        sim = (q.astype(np.float64) * compressed).sum(1)
        costs[name] = dict(
            cosine_min=float(sim.min()),
            cosine_mean=float(sim.mean()),
            cosine_quantiles=np.quantile(sim, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
            bytes=int(digits.nbytes),
            distinct=len(np.unique(digits, axis=0)),
            plain=int(q.nbytes),
        )
    np.savez(target, **tables)
    files[target.name] = sha(target)
    return dict(training=order, dictionaries=costs, packing_seconds=perf_counter() - t)


@torch.inference_mode()
def embeddings(model, x):
    a, b = [], []
    for start in range(0, len(x), 512):
        feature, k = model.see(x[start : start + 512])
        a.append(feature.cpu().numpy())
        b.append(k.cpu().numpy())
    z = np.concatenate(a)
    assert np.isfinite(z).all() and np.max(np.abs(np.linalg.norm(z, axis=1) - 1)) < 1.0e-5
    return z, np.concatenate(b)


def masks(part, device):
    a = np.fromfile(TARGET / (part + ".code"), np.uint8).reshape(-1, 128)
    changes = np.load(LOCAL / (part + "-physical.npz"))
    for idx, z in zip(changes["rows"], changes["canvas"], strict=True):
        a[idx] = np.frombuffer(outline(z), np.uint8)
    return torch.from_numpy(np.unpackbits(a, axis=1)).to(device, torch.float16)


def local_array(novel):
    chunks = groups(novel)
    # pad by repeating each last index, preserving the earlier winner on ties
    return np.stack([np.pad(ids, (0, 32 - len(ids)), mode="edge") for ids in chunks])


def best_local(table, array):
    choices = table[:, array].argmax(-1)
    return array.gather(1, choices.T).T


@torch.inference_mode()
def comparison(query, table, bank):
    """All local subgroups are evaluated for every question without any query class."""
    n = len(bank["classes"])
    device = query.device
    chunks = torch.as_tensor(local_array(bank["novel"]), device=device)
    novel = torch.as_tensor(np.flatnonzero(bank["novel"]), device=device)
    sizes = table.sum(1, dtype=torch.float32)
    offs = bank["offsets"]
    slots = np.repeat(np.arange(n), np.diff(offs))
    ordinal = np.arange(len(slots)) - offs[slots]
    rank = np.argsort(bank["items"])
    keep0 = ~bank["novel"][slots[rank]]
    slot = torch.as_tensor(slots[rank], device=device)
    keep = [torch.as_tensor(keep0 | (ordinal[rank] < k), device=device) for k in SHOTS]
    keys = {}

    def record(tag, values):
        keys.setdefault(tag, []).append(values.int().cpu().numpy())

    # Dot products of 1,024 binary pixels are exact integers in binary16.
    for tiles in query.split(96):
        dots = (tiles @ table.T).float()
        ratios = dots * 2 / (tiles.sum(1, dtype=torch.float32)[:, None] + sizes).clamp_min(1)
        for k, mask in zip(SHOTS, keep, strict=True):
            scores = torch.full((len(tiles), n), -1.0, device=device)
            scores.scatter_reduce_(
                1, slot[None, :].expand(len(tiles), -1), torch.where(mask, ratios, -1.0), reduce="amax"
            )
            record("all" + str(k), scores.argmax(1))
            record("new" + str(k), novel[scores[:, novel].argmax(1)])
            record("local" + str(k), best_local(scores, chunks))
    return {key: np.concatenate(v) for key, v in keys.items()}


def evidence(phase, pin):
    p = seal(phase)
    if not pin or sha(p) != pin:
        raise ValueError("Unverified optical evidence")
    d = read(p)
    assert d["phase"] == phase and d["implementation"] == sha(INFERENCE)
    assert d["source"] == ORIGINAL and sha(field.PREP) == ORIGINAL
    for f, h in d["files"].items():
        if sha(LOCAL / f) != h:
            raise ValueError("Corrupt optical projection")
    for arm, h in d["fits"].items():
        fit.reviewed(arm, h)
    return d


def check(phase, args):
    if phase == "initial":
        assert len(args) == 2
        return dict(zip(fit.ARMS[:2], args, strict=True)), {}
    if phase == "deployment":
        assert len(args) == 2 and sha(FIRST) == args[1]
        q = read(FIRST)
        assert fit.reviewed("all", args[0])["decision"] == args[1]
        evidence("initial", q["states"])
        return {"all": args[0]}, {str(FIRST): args[1]}
    if phase == "test":
        assert len(args) == 1 and sha(CAL) == args[0]
        q = read(CAL)
        assert q["decision"] == sha(FIRST)
        a = evidence("initial", read(FIRST)["states"])
        b = evidence("deployment", q["states"])
        return a["fits"] | b["fits"], {str(CAL): args[0], str(FIRST): q["decision"]}
    raise ValueError("Bad phase")


def collect(owner, phase, args):
    start = perf_counter()
    cg = fit.admit()
    assert not seal(phase).exists() and owner.world == 1
    verify(fit.INPUT)
    fits, bindings = check(phase, args)
    assert tuple(fits) == MODES[phase]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    part = "test" if phase == "test" else "dev"
    bank = dict(np.load(BASE))
    pool = field.physical(part, ORIGINAL)
    memory = field.physical("fit", ORIGINAL) if phase != "test" else None
    estimates = {}
    files = {}
    for arm, pin in fits.items():
        fit.reviewed(arm, pin)
        model = Eye()
        model.load_state_dict(load_file(fit.paths(arm)[1]))
        model.to(owner.device, memory_format=torch.channels_last).eval()
        t = perf_counter()
        y, k = embeddings(model, pool)
        target = LOCAL / (arm + "-" + part + ".npz")
        np.savez(target, z=y, kind=k)
        files[target.name] = sha(target)
        info = dict(queries=len(y), seconds=perf_counter() - t)
        if memory is not None:
            t = perf_counter()
            z, _ = embeddings(model, memory)
            info["encoding_seconds"] = perf_counter() - t
            f = LOCAL / (arm + "-supports.npy")
            np.save(f, z)
            files[f.name] = sha(f)
            info.update(export(arm, z, bank, files))
        estimates[arm] = info
        print(arm, part, info, flush=True)
        del model
    dice = None
    if phase != "deployment":
        t = perf_counter()
        answers = comparison(masks(part, owner.device), masks("fit", owner.device), bank)
        f = LOCAL / ("overlap-" + part + ".npz")
        np.savez(f, **answers)
        files[f.name] = sha(f)
        dice = perf_counter() - t
    result = dict(
        implementation=sha(INFERENCE),
        source=ORIGINAL,
        fits=fits,
        bindings=bindings,
        phase=phase,
        files=files,
        descriptors=estimates,
        comparison_seconds=dice,
        gpu=owner.usage(),
        peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
        wall=perf_counter() - start,
    )
    assert result["gpu"][0]["peak"] < 14 * 2**30 and not result["swap"]
    write(seal(phase), result)
    print("verified", phase, sha(seal(phase)), result["wall"], flush=True)


if __name__ == "__main__":
    with fit.job(fraction=0.56) as device:
        collect(device, sys.argv[1], sys.argv[2:])
