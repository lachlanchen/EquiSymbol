"""Complete line-camera fits. No passage from either evaluation is used here."""

from __future__ import annotations

from hashlib import sha256
import os
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save
import torch

from equisymbol import visual_features as net
from research.glyph_law.inputs import bounds
from research.line_eye import train as old
from research.line_context import train as other
from research.stream_legend import sha, read, write
from . import coverage as c, learning as task, target

PUBLIC = c.PUBLIC
PRIVATE = c.PRIVATE
CODE = (
    "research/visual_features/train.py",
    "research/line_context/train.py",
    "research/line_context/reprint.py",
)


def paths(arm):
    if arm not in net.ARMS:
        raise ValueError("Choose an original condition")
    return PUBLIC / (arm + ".json"), PUBLIC / (arm + ".safetensors")


def binding(arm, proof):
    doc = target.inspect(proof)
    return dict(
        arm=arm,
        truth=proof,
        context=doc["bindings"]["weights"],
        code={f: sha(f) for f in CODE},
        seed=c.SEED,
    )


def supplement(n, device):
    arrays = []
    for name, shape, dtype in zip(
        c.m.FILES, [(n, 32, c.m.WIDTH), (n, c.m.CAP), (n, c.m.CAP, 2)], ["u1", "<u2", "<f4"], strict=True
    ):
        array = np.memmap(c.DATA / name, mode="c", dtype=dtype, shape=shape)
        if name == "labels.u16":
            array = array.astype(np.int32)
        arrays.append(torch.from_numpy(array).to(device))
    return tuple(arrays)


def material(proof, arm, device):
    doc = target.inspect(proof)
    extra_count = target.materials(target.SOURCE)
    first = old.training_pixels(device)
    ink, xy = other.other(device, first[1])
    second = (ink, first[1], xy)
    extra = supplement(extra_count, device)
    features, hidden, direct, swapped = target.restore(doc, device)
    index = swapped if arm == "rotated" else direct
    return (first, second), extra, features, hidden, torch.from_numpy(index).to(device)


def batch(view, extra, rows, supplemented):
    return tuple(
        torch.cat((a.index_select(0, rows), b.index_select(0, supplemented)), 0)
        for a, b in zip(view, extra, strict=True)
    )


def schedule(i, n_extra):
    rng = np.random.Generator(np.random.PCG64(c.SEED + i))
    m = task.BANDS
    book = rng.permutation(old.N).reshape(m, task.REAL)
    extra = rng.integers(0, n_extra, size=(m, task.EXTRA))
    assert book.shape[0] * book.shape[1] == old.N
    return book, extra


def seal(body, path, bindings):
    metadata = {"context": bindings["context"], "learning": bindings["arm"]}
    body = body.eval().requires_grad_(False)
    values = {k: v.cpu().contiguous() for k, v in body.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in values.values())
    raw = save(values, metadata=metadata)
    digest = sha256(raw).hexdigest()
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as f:
        f.write(raw)
    replay = net.restore(tmp, digest, "cpu")
    assert all(torch.equal(v, replay.state_dict()[k]) for k, v in values.items())
    tmp.rename(path)
    assert sha(path) == digest
    return dict(
        weights=digest,
        bytes=len(raw),
        parameters=sum(p.numel() for p in body.parameters()),
        buffers=sum(p.numel() for p in body.buffers()),
        temperature=float(body.scale()),
    )


def restore(arm, seal, reader):
    path, weights = paths(arm)
    if not __debug__ or sha(path) != seal:
        raise ValueError("Require signed fit")
    info = read(path)
    bound = info["bindings"]
    if (
        bound["arm"] != arm
        or bound["context"] != reader.fit
        or info["steps"] != task.STEPS
        or info["parameters"] != net.PARAMETERS
        or len(info["history"]) != task.PASSES
    ):
        raise ValueError("Unexpected teacher or terminal fit")
    return net.FeatureReader.load(reader, weights, info["weights"])


def controls(pins):
    history = []
    for name, digest in zip(net.ARMS, pins, strict=True):
        path, weights = paths(name)
        assert sha(path) == digest
        info = read(path)
        assert sha(weights) == info["weights"] and info["bindings"]["arm"] == name
        history.append(info)
    b = history[0]
    assert b["steps"] == task.STEPS and len(b["history"]) == task.PASSES
    for item in history[1:]:
        for k in ("initial", "aux_initial", "steps", "parameters", "training_only"):
            assert item[k] == b[k]
        assert item["bindings"] == {**b["bindings"], "arm": item["bindings"]["arm"]}
        for x, y in zip(item["history"], b["history"], strict=True):
            for k in ("view", "order", "coverage", "rng", "steps"):
                assert x[k] == y[k]
            for k in ("observed", "visible", "hidden", "coverage", "aux_sites", "extras"):
                assert x["training"][k] == y["training"][k]
    return b["bindings"]


def main(arm, proof):
    before = perf_counter()
    bounds(20, True)
    dst, file = paths(arm)
    if dst.exists() or file.exists():
        raise FileExistsError(dst)
    b = binding(arm, proof)
    with old.job(0.74) as gpu:
        assert gpu.world == 1
        device = gpu.device
        initial_energy = old.energy(gpu.gpus)
        real, extra, bank, context, addresses = material(proof, arm, device)
        torch.manual_seed(c.SEED)
        model = task.Student(arm).to(device).train()
        model.camera.to(memory_format=torch.channels_last)
        initial = sha256(old.state(model.camera)).hexdigest()
        aux = sha256(old.state(model.predict)).hexdigest()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.002, betas=(0.9, 0.98), weight_decay=0.02, fused=True
        )
        rng = torch.Generator(device=device).manual_seed(c.SEED + 1)
        step = 0
        history = []
        print("start", arm, initial, aux, target.guard(before), flush=True)
        torch.cuda.synchronize()
        start = previous = perf_counter()
        for i in range(task.PASSES):
            primary, addition = schedule(i, len(extra[0]))
            rows = torch.as_tensor(primary, device=device)
            supplements = torch.as_tensor(addition, device=device)
            view = real[i % 2]
            norms = torch.zeros((task.BANDS, 2), device=device)
            sums = torch.zeros(len(task.COUNTS), device=device, dtype=torch.float64)
            for j in range(task.BANDS):
                original = rows[j]
                example = batch(view, extra, original, supplements[j])
                indices = addresses.index_select(0, original)
                lr = task.rate(step)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, stats = task.loss(model, example, context, indices, bank, rng)
                loss.backward()
                for col, layer in enumerate((model.camera, model.predict)):
                    norms[j, col] = torch.nn.utils.clip_grad_norm_(
                        layer.parameters(), 1.0, foreach=True, error_if_nonfinite=True
                    )
                optimizer.step()
                step += 1
                sums += stats
            torch.cuda.synchronize()
            end = perf_counter()
            if not torch.isfinite(sums).all() or not torch.isfinite(norms).all():
                raise ArithmeticError("Nonfinite objective")
            summary = task.report(sums)
            assert (
                summary["coverage"] == old.LENGTH and summary["extras"] == task.BANDS * task.EXTRA * 10
            )
            assert summary["observed"] + summary["hidden"] == old.LENGTH + summary["extras"]
            assert 0 < summary["forecast"] <= summary["aux_sites"] <= summary["hidden"]
            elapsed = end - previous
            record = dict(
                epoch=i + 1,
                view=i % 2,
                order=target.fingerprint(primary),
                coverage=target.fingerprint(addition),
                rng=target.fingerprint(rng.get_state().cpu().numpy()),
                steps=step,
                rate=lr,
                temperature=float(model.camera.scale().detach()),
                seconds=elapsed,
                max_norm=norms.amax(dim=0).tolist(),
                clipped=(norms > 1.0).sum(dim=0).tolist(),
                training=summary,
            )
            history.append(record)
            print(
                "epoch",
                i + 1,
                step,
                round(elapsed, 2),
                round(summary["loss"], 5),
                summary["forecast"],
                round(summary["prediction"], 5),
                round(summary["anchor"], 5),
                flush=True,
            )
            previous = end
            target.guard(before)
        assert step == task.STEPS and len(optimizer.state) == len(list(model.parameters()))
        assert all(int(z["step"].item()) == step for z in optimizer.state.values())
        result = seal(model.camera, file, b)
        assert b == binding(arm, proof)
        torch.cuda.synchronize()
        result.update(
            bindings=b,
            initial=initial,
            aux_initial=aux,
            training_only=sum(p.numel() for p in model.predict.parameters()),
            steps=step,
            history=history,
            training_seconds=previous - start,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            invocation=os.environ.get("INVOCATION_ID"),
            board=[initial_energy, old.energy(gpu.gpus)],
            cost=target.guard(before),
        )
        write(dst, result)
        print("terminal", arm, result["cost"], result["weights"], sha(dst), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
