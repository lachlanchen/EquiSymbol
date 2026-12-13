"""Pooled three-stage residual fitting. Reuse the original trainer under separate output roots."""

from __future__ import annotations
import importlib.util
import sys
import time
import cv2
import numpy as np
import torch
from torch.nn.functional import normalize

from radial.stream_shared_brush import (
    SharedBrush,
    restore,
    STAGES,
    GROUPS,
    BLOCKS,
    WORDS,
    D,
    FULL,
    BOOKS,
    LENGTH,
)
from research.stream_packed_dictionary import labels, at, update
from research.stream_writing_draws import (
    stamp,
    Draws,
    gpu,
    resources,
    SEED,
    END,
    SINGLE,
    GROUPS as BATCH_GROUPS,
)
from research.stream_writing_faces import LOCAL as PREVIOUS, PUB as STUDY
from research.train_stream_writing import load_dense, files as past, save, order_check
from research.select_stream_packed import frozen
from research.stream_legend import sha, read, write

ROOT = PREVIOUS / "shared"
PUB = STUDY / "shared"
FIT = PUB / "fit.json"
PROTOCOL = "0ddc812ccc7f0125c57f7e9464f6e3d69ad668625c84632118c2d8e23219b6cc"
FIRST = "2fc419656e6fc7bd1fed7720f6802a8448de9f174073856dbb1667301d6ba7c2"
INIT = 841039
PROGRAMS = (
    "research/train_stream_shared_brush.py",
    "radial/stream_shared_brush.py",
    "research/train_stream_writing.py",
    "research/stream_packed_dictionary.py",
    "research/train_stream_packed_brush.py",
    "research/stream_writing_draws.py",
    "radial/stream_packed_brush.py",
)


def trainer():
    # The earlier training receipts bind the exact program. Load an isolated
    # instance to change only its output directories, leaving every import intact.
    spec = importlib.util.spec_from_file_location("_shared_camera_train", PROGRAMS[2])
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    train.LOCAL, train.PUB = ROOT, PUB
    assert all(train.files(k) == files(k) for k in ("direct", "refit"))
    return train


def files(k):
    if k not in ("direct", "refit"):
        raise ValueError("unknown model")
    return ROOT / (k + ".safetensors"), PUB / (k + ".json"), ROOT / (k + "-optimizer.pt")


def source(pin):
    if not __debug__ or pin != FIRST or sha(PUB / "plan.md") != PROTOCOL:
        raise ValueError("incorrect registration")
    paths, _, choice = frozen(pin)
    assert choice == ("faces", False)
    info = read(past("dense")[1])
    assert info["initial"] == sha(paths["faces"]) and info["steps"] == END
    return paths["faces"], dict(
        option=pin,
        protocol=PROTOCOL,
        draws=info["pins"]["draws"],
        order=info["schedule_used"],
        teacher=info["initial"],
        control=sha(past("dense")[1]),
        programs={k: sha(k) for k in PROGRAMS},
    )


def sealed(pin):
    if not pin or sha(FIT) != pin:
        raise ValueError("missing shared camera")
    doc = read(FIT)
    _, pins = source(doc["pins"]["option"])
    assert doc["pins"] == pins
    paths = {}
    for k in ("direct", "refit"):
        net, card, _ = files(k)
        assert sha(card) == doc["models"][k]
        r = read(card)
        assert r["weights"] == sha(net) and r["bytes"] == net.stat().st_size and r["pins"] == pins
        if k == "direct":
            book = r["dictionary"]
            assert r["initial"] == pins["teacher"]
            assert book["packed_bytes"] == 1247040 and book["trainable"] == 1621806
            assert book["counting_choices"] == book["trainable"] + 1197888
        else:
            assert r["initial"] == sha(paths["direct"]) and r["method"] == "refit"
            assert r["steps"] == r["curve"][-1]["step"] == END and r["seed"] == SEED
            assert r["parameters"] == book["trainable"] and r["singles"] == SINGLE * END
            assert r["groups"] == BATCH_GROUPS * END and r["schedule_used"] == pins["order"]
            assert r["order"] == read(past("dense")[1])["order"]
        paths[k] = net
    return paths, book


def pooled(x):
    return x.reshape(-1, BLOCKS // GROUPS, GROUPS, D).transpose(0, 2).contiguous().flatten(1, 2)


def addresses(keys, n):
    # Flattening pooled() makes successive samples index the same block pair.
    return (
        torch.stack(keys)
        .reshape(STAGES, GROUPS, BLOCKS // GROUPS, n)
        .permute(3, 0, 2, 1)
        .reshape(n, LENGTH)
        .byte()
    )


@torch.no_grad()
def compress(net):
    if net.training or net.names.shape[1] != FULL or len(net.names) < WORDS:
        raise ValueError("expected a frozen full table")
    rng = np.random.Generator(np.random.PCG64(INIT))
    n = len(net.names)
    x = pooled(normalize(net.names.detach().float(), dim=1))
    residue = x

    def distortion(z):
        return float(z.square().sum() / n)

    keys = []
    centers = []
    stages = []
    for i in range(STAGES):
        initial = np.stack([rng.choice(x.size(1), WORDS, replace=False) for _ in range(GROUPS)])
        c = at(residue, torch.from_numpy(initial).to(x.device))
        errors = []
        for _ in range(30):
            a = labels(residue, c)
            c = update(residue, c, a)
            errors.append(distortion(residue - at(c, a)))
        a = labels(residue, c)
        keys.append(a)
        centers.append(c)
        residue = residue - at(c, a)
        end = distortion(residue)
        assert all(q <= p + 1e-6 for p, q in zip(errors, errors[1:] + [end]))
        stages.append(dict(stage=i, initial=stamp(initial), curve=errors, error=end))
    improvements = []
    for sweep in range(4):
        for i in range(STAGES):
            target = x
            for j in range(STAGES):
                if j != i:
                    target = target - at(centers[j], keys[j])
            keys[i] = labels(target, centers[i])
            centers[i] = update(target, centers[i], keys[i])
            residue = target - at(centers[i], keys[i])
            e = distortion(residue)
            assert e <= end + 1e-6
            end = e
            improvements.append(dict(sweep=sweep, stage=i, distortion=e))
    codes = addresses(keys, n).contiguous()
    atoms = torch.cat(centers, dim=0).contiguous()
    assert codes.shape == (n, LENGTH) and atoms.shape == (BOOKS, WORDS, D)
    out = SharedBrush(net, codes, atoms)
    # Check physical order against the exact assignments made on the pooled rows.
    assert torch.allclose(x - pooled(out.rows()), residue, rtol=1e-5, atol=2e-7)
    delta = (normalize(net.names.double(), dim=1) - normalize(out.rows(double=True), dim=1)).norm(dim=-1)
    size = net.names.nbytes
    total = atoms.nbytes + codes.nbytes
    discrete = codes.numel()
    parameters = sum(p.numel() for p in out.parameters())
    a = codes.cpu().numpy()
    return out, dict(
        seed=INIT,
        stages=stages,
        sweeps=improvements,
        mean=float(delta.mean()),
        largest=float(delta.max()),
        addresses=codes.nbytes,
        atoms=atoms.nbytes,
        dense_bytes=size,
        packed_bytes=total,
        table_ratio=size / total,
        distinct_keys=len(np.unique(a, axis=0)),
        address_hash=stamp(a),
        dense=sum(p.numel() for p in net.parameters()),
        trainable=parameters,
        choices=discrete,
        counting_choices=parameters + discrete,
        active_atoms=[len(np.unique(b)) for k in keys for b in k.cpu().numpy()],
    )


def fit(pin, direct_sha=None, resume=None):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    assert not FIT.exists()
    ROOT.mkdir(parents=True, exist_ok=True)
    initial, pins = source(pin)
    train = trainer()
    new, card, _ = files("direct")
    model, final, _ = files("refit")
    with gpu() as (run, cg):
        torch.set_float32_matmul_precision("highest")
        if direct_sha is None:
            assert not new.exists() and not card.exists() and resume is None
            original = load_dense(initial).eval().requires_grad_(False).to(run.device)
            tiny, numbers = compress(original)
            mark = save(new, tiny)
            assert torch.equal(tiny.rows(), restore(new, 24956).eval().to(run.device).rows())
            write(
                card,
                dict(
                    weights=mark,
                    bytes=new.stat().st_size,
                    initial=pins["teacher"],
                    pins=pins,
                    dictionary=numbers,
                    cost=resources(run, cg, start),
                ),
            )
            direct_sha = sha(card)
            print(
                "direct",
                direct_sha,
                numbers["mean"],
                numbers["largest"],
                numbers["trainable"],
                flush=True,
            )
            del original, tiny
        assert (
            sha(card) == direct_sha and read(card)["pins"] == pins and sha(new) == read(card)["weights"]
        )
        src = Draws(pins["draws"], "faces", run.device)
        order_check(src, "faces")
        ref = (
            load_dense(initial)
            .eval()
            .requires_grad_(False)
            .to(run.device, memory_format=torch.channels_last)
        )
        net = restore(new, 24956)
        last = train.execute(
            run,
            cg,
            pins,
            "refit",
            net,
            src,
            END,
            sha(new),
            resume=resume,
            ref=ref,
            unpack=SharedBrush.rows,
        )
        assert stamp(net.names.cpu().numpy()) == read(card)["dictionary"]["address_hash"]
        assert sha(final) == last and sha(model) == read(final)["weights"]
        assert source(pin)[1] == pins and time.perf_counter() - start < 5400
        write(
            FIT,
            dict(
                pins=pins, models={"direct": direct_sha, "refit": last}, cost=resources(run, cg, start)
            ),
        )
        sealed(sha(FIT))
        print("sealed", sha(FIT), flush=True)


if __name__ == "__main__":
    fit(*sys.argv[1:])
