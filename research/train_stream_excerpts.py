"""Further native-only editorial training on one GPU, without held calls."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import sys
import hashlib

import cv2
import numpy as np
import torch
from safetensors.torch import save_file, load_file

from radial.stream_atlas import features
from radial.stream_excerpt_reader import CHOSEN, NATIVE, MODEL, ASSISTANT
from research import train_stream_illustrate as prior
from research import stream_excerpt_data as data
from research import recount_stream_excerpt_training as audit
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.stream_foreign_features import resources

MODEL = Path(MODEL)
PADDING = MODEL.with_name("first-attempt.json")
SHAPES = "60c92732b09ef9bcb2a1ec50fd2361c3117bbba736ba65137b266889a77e4411"
WEIGHTS = data.source.HERE / "reader.safetensors"


def pins():
    if not __debug__ or sha(ASSISTANT) != NATIVE or sha(prior.CHOICE) != CHOSEN:
        raise ValueError("Changed model lineage")
    registered = read(prior.CHOICE)
    base = prior.verified("pointer", registered["arms"]["pointer"])
    assert base["weights"] == registered["selected"] == sha(base["file"])
    assert registered["choice"] == "pointer" and prior.bindings() == registered["inputs"]
    checks = prior.bindings() | {
        k: sha(k)
        for k in (
            "research/train_stream_excerpts.py",
            "research/check_stream_excerpt_padding.py",
            "research/train_stream_interleaved.py",
            str(PADDING),
            "research/recount_stream_excerpt_training.py",
            "research/stream_foreign_features.py",
            "radial/stream_excerpt_reader.py",
            "radial/stream_illustrated_writer.py",
            "radial/stream_local_words.py",
        )
    }
    return checks, base


def checked(material, proof):
    fixed, base = pins()
    corpus = data.checked(material)
    assert proof and sha(audit.OUT) == proof
    b = read(audit.OUT)
    assert b["data"] == material and b["verifier"] == sha("research/recount_stream_excerpt_training.py")
    assert (
        b["checked"]["frames"] == corpus["requests"] * 2
        and b["checked"]["token_digest"] == corpus["assets"]["tokens"]
    )
    assert b["cost"]["swap_bytes"] == corpus["cost"]["swap_bytes"] == 0
    return fixed, base, corpus


def batch_cost(fit):
    """The update envelope bounds the sum of its locally padded chunks."""
    padded = micro = 0
    digest = hashlib.sha256()
    for group in fit.groups(1):
        for rows in fit.chunks(group):
            size = len(rows)
            width = ((int(fit.lengths[rows].max()) + 7) // 8) * 8
            actions = int(fit.idx["reply"][rows].sum())
            if not 0 < width * size <= 8192:
                raise ArithmeticError("Invalid minibatch")
            digest.update(np.asarray([size, width, actions], "<u4").tobytes())
            padded += size * width
            micro += 1
    return dict(padded=padded, micro=micro, shapes=digest.hexdigest())


def train(material, proof):
    start = perf_counter()
    if not __debug__ or MODEL.exists() or WEIGHTS.exists():
        raise FileExistsError("native editor already run")
    cv2.setNumThreads(1)
    fixed, previous, manifest = checked(material, proof)
    fit = data.Data()
    assert fit.seal(1) == manifest["order"]
    total = manifest["order"]["updates"]
    assert sha(PADDING) == SHAPES
    replay = read(PADDING)
    known = replay["replay"]
    assert replay["data"] == material and replay["constructor"] == sha(prior.__file__)
    assert replay["verifier"] == sha("research/check_stream_excerpt_padding.py")
    assert known["updates"] == total and known["upper"] == manifest["order"]["padded_actions"]
    assert known["positions"] == manifest["positions"] and known["supervised"] == manifest["supervised"]
    actual = batch_cost(fit)
    if any(known[k] != v for k, v in actual.items()):
        raise ArithmeticError("Minibatches differ from independent CPU reconstruction")
    assert known["positions"] <= actual["padded"] <= known["upper"]
    torch.manual_seed(data.SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with job(0.76) as w:
        if (
            w.world != 1
            or "4090" not in torch.cuda.get_device_name()
            or not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("one 4090 required")
        backbone = prior.restore("chosen", prior.LANG, w.device)
        net = backbone.net
        desc = backbone.census()
        table = net.dic().detach()
        assert desc == previous["parent"] and not net.training and table.dtype == torch.float32
        edit = prior.model(net.cfg, w.device, "pointer")
        warm = load_file(previous["file"])
        edit.load_state_dict(warm, strict=True)
        edit.requires_grad_(True)
        assert edit.learned == sum(p.numel() for p in edit.parameters() if p.requires_grad) == 1357698
        reader = prior.load_reader(prior.STROKE, w.device)
        raw = torch.from_numpy(np.load(data.FOLDER / "ink.npy", allow_pickle=False))
        ink = features(reader.model, raw, reader.views, cap=256).detach().clone()
        assert not ink.requires_grad and len(ink) == manifest["images"]
        visual = dict(
            dim=list(ink.shape),
            sha=hashlib.sha256(ink.cpu().numpy().tobytes()).hexdigest(),
            source=manifest["assets"]["ink.npy"],
            sensor=sum(p.numel() for p in reader.model.parameters()),
        )
        opt = torch.optim.AdamW(
            edit.parameters(), lr=prior.rate(1, total), weight_decay=0.01, betas=(0.9, 0.95), fused=True
        )
        logs = []
        print("ready", edit.learned, total, manifest["positions"], visual, flush=True)
        k, result = prior.run_epoch(net, table, edit, fit, ink, opt, 1, 0, total, start, logs)
        if (
            result["order"] != manifest["order"]["digest"]
            or k != total
            or any(p.grad is not None for p in net.parameters())
        ):
            raise ArithmeticError("Wrong schedule or parameter update")
        assert result["actions"] == manifest["supervised"]
        assert result["padded"] == actual["padded"] and result["micro"] == actual["micro"]
        trained = {name: p.detach().contiguous().cpu() for name, p in edit.state_dict().items()}
        assert all(torch.isfinite(p).all() for p in trained.values())
        changes = {
            n: int(torch.count_nonzero(trained[n] != warm[n])) for n, _ in edit.named_parameters()
        }
        assert sum(changes.values()) > 0
        assert checked(material, proof) == (fixed, previous, manifest)
        temp = WEIGHTS.with_suffix(".part")
        save_file(trained, str(temp))
        reset = load_file(str(temp))
        edit.load_state_dict(reset, strict=True)
        assert all(torch.equal(reset[k], v) for k, v in trained.items())
        stats = resources(start)
        if (
            stats["swap"]
            or stats["wall_seconds"] > 21600
            or stats["allocated"] > 19 * 2**30
            or stats["cgroup_peak"] > 20 * 2**30
        ):
            raise ArithmeticError("Resource ceiling")
        temp.rename(WEIGHTS)
        report = dict(
            bindings=fixed,
            minibatches=actual,
            first_attempt=SHAPES,
            backbone=NATIVE,
            start=CHOSEN,
            predecessor=previous["weights"],
            parent=desc,
            images=visual,
            steps=k,
            seed=data.SEED,
            updated=edit.learned,
            modified=changes,
            version=torch.__version__,
            data=material,
            checks=proof,
            logs=logs,
            cost=stats,
            file=str(WEIGHTS),
            weights=sha(WEIGHTS),
            bytes=WEIGHTS.stat().st_size,
        )
        report["pass"] = result
        write(MODEL, report)
        print("sealed", sha(MODEL), report["weights"], result, stats, flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
