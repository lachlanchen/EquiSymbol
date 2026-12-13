"""Native contrastive requests. Same optimizer, two serial final fits."""

from __future__ import annotations
from time import perf_counter
import sys
import hashlib
import cv2
import numpy as np
import torch
from safetensors.torch import save_file, load_file

from radial.stream_atlas import features
from research import train_stream_excerpts as initial
from research import stream_order_training as data
from research import check_stream_order_training as audit
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.stream_foreign_features import resources

qs = data.qs
prior = initial.prior
SEED = 848184
RECIPE = qs.PUB / "procedure.md"


def locations(mode):
    if mode not in data.MODES:
        raise ValueError("Expected late or early")
    return qs.PUB / (mode + "-fit.json"), qs.PRIVATE / (mode + "-reader.safetensors")


def checked(proof, recipe):
    if not __debug__ or not recipe or sha(RECIPE) != recipe or sha(initial.MODEL) != qs.FIT:
        raise ValueError("Incorrect starting point")
    manifest, check = audit.verify(proof)
    fixed, parent = initial.pins()
    previous = read(initial.MODEL)
    assert (
        previous["bindings"] == fixed
        and previous["predecessor"] == parent["weights"]
        and not previous["cost"]["swap"]
    )
    assert sha(previous["file"]) == previous["weights"] and previous["parent"] == parent["parent"]
    assert check["checked"]["frames"] == 2 * manifest["requests"]
    assert check["cost"]["swap_bytes"] == manifest["cost"]["swap_bytes"] == 0
    tags = {
        str(p): sha(p)
        for p in (
            RECIPE,
            initial.MODEL,
            audit.OUT,
            data.FILE,
            "research/train_stream_order.py",
            "research/emit_stream_order.py",
            "research/emit_stream_excerpts.py",
            "research/emit_stream_dialogue.py",
            "radial/stream_placement_reader.py",
        )
    }
    return fixed | tags, previous, manifest, check


def verify(mode, pin, proof, recipe):
    log, f = locations(mode)
    if not pin or sha(log) != pin:
        raise ValueError("Unsealed writer")
    fixed, previous, manifest, check = checked(proof, recipe)
    x = read(log)
    assert x["lineage"] == qs.FIT and x["predecessor"] == previous["weights"] and x["bindings"] == fixed
    assert (
        x["mode"] == mode
        and x["file"] == str(f)
        and sha(f) == x["weights"]
        and x["steps"] == manifest["order"]["updates"]
    )
    assert (
        x["tokens"] == check["checked"]["tokens"][mode]
        and x["pass"]["actions"] == manifest["supervised"]
    )
    assert (
        x["seed"] == SEED
        and x["checks"] == proof
        and x["procedure"] == recipe
        and x["data"] == audit.MATERIAL
    )
    assert x["pass"]["order"] == manifest["order"]["digest"] and not x["cost"]["swap"]
    return x


def train(mode, proof, recipe):
    model_path, weights = locations(mode)
    start = perf_counter()
    if model_path.exists() or weights.exists():
        raise FileExistsError("Already trained")
    cv2.setNumThreads(1)
    fixed, previous, manifest, check = checked(proof, recipe)
    fit = data.Data(mode)
    tokens = hashlib.sha256(fit.ids).hexdigest()
    assert tokens == check["checked"]["tokens"][mode] and fit.seal(1) == manifest["order"]
    known = check["schedule"]
    total = manifest["order"]["updates"]
    actual = initial.batch_cost(fit)
    assert (
        total == known["updates"]
        and known["positions"] == manifest["positions"]
        and known["supervised"] == manifest["supervised"]
    )
    if any(known[k] != v for k, v in actual.items()):
        raise ArithmeticError("Minibatches differ from paired audit")
    torch.manual_seed(SEED)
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
        assert checked(proof, recipe) == (fixed, previous, manifest, check)
        temp = weights.with_suffix(".part")
        save_file(trained, str(temp))
        reset = load_file(str(temp))
        edit.load_state_dict(reset, strict=True)
        assert all(torch.equal(reset[k], v) for k, v in trained.items())
        stats = resources(start)
        if (
            stats["swap"]
            or stats["wall_seconds"] > 14400
            or stats["allocated"] > 19 * 2**30
            or stats["cgroup_peak"] > 20 * 2**30
        ):
            raise ArithmeticError("Resource ceiling")
        temp.rename(weights)
        report = dict(
            bindings=fixed,
            minibatches=actual,
            mode=mode,
            procedure=recipe,
            lineage=qs.FIT,
            tokens=tokens,
            backbone=initial.NATIVE,
            predecessor=previous["weights"],
            parent=desc,
            images=visual,
            steps=k,
            seed=SEED,
            updated=edit.learned,
            modified=changes,
            version=torch.__version__,
            data=audit.MATERIAL,
            checks=proof,
            logs=logs,
            cost=stats,
            file=str(weights),
            weights=sha(weights),
            bytes=weights.stat().st_size,
        )
        report["pass"] = result
        write(model_path, report)
        assert verify(mode, sha(model_path), proof, recipe) == read(model_path)
        print("sealed", sha(model_path), report["weights"], result, stats, flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
