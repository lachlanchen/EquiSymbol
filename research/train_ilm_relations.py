"""Train one immutable small optical reader. Check all pair draws on device."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import save

from radial.ilm import miniature, relations
from research import relate_ilm_impressions as source
from research.stream_legend import sha, read, write

parent = source.parent
course = source.course
FITS = source.PUBLIC / "fits"
MODELS = parent.MODELS / "relations"
NAMES = ("pair_loss", "geometry_loss", "sample_accuracy", "cosine", "center_sq", "gradient")
SCRIPTS = [Path(__file__), Path(miniature.__file__), Path(relations.__file__), Path(course.__file__)]


def tag(arm, seed):
    if arm not in relations.ARMS or seed not in course.SEEDS:
        raise ValueError("unexpected arm or seed")
    return f"{seed}-{arm}"


def paths(arm, seed):
    name = tag(arm, seed)
    return FITS / (name + ".json"), MODELS / (name + ".safetensors")


def config(pin):
    t = source.stored(pin)
    prep = t["bindings"]["preparation"]
    base = parent.config(prep, t["bindings"]["check"])
    return dict(
        controls=base,
        teachers=pin,
        code={str(p.resolve().relative_to(Path.cwd())): sha(p) for p in SCRIPTS},
        relation=relations.WEIGHT,
        inv_temperature=relations.INVERSE_T,
        batch=course.BATCH,
        steps=course.STEPS,
        features=miniature.DIM,
    )


def counts(model):
    return dict(
        parameters=parent.size(model),
        buffers=sum(v.numel() for v in model.buffers()),
        parameter_bytes=sum(v.numel() * v.element_size() for v in model.parameters()),
        buffer_bytes=sum(v.numel() * v.element_size() for v in model.buffers()),
    )


def train(device, prep, arm, seed, destination):
    t = perf_counter()
    old = read(parent.FITS / (parent.tag("detached", seed) + ".json"))
    images, widths = source.data.fit_images(prep)
    ids, v, order = course.schedule(widths, seed)
    assert old["ids_views"] == order
    ix, alternate, bank, canonical = [
        torch.from_numpy(x).to(device) for x in (ids, v, images, source.array(arm, seed))
    ]
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1_000_000)
    net = miniature.Miniature().to(device=device, memory_format=torch.channels_last)
    init = parent.digest(net)
    assert parent.size(net) == 124480
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=course.rate(1), weight_decay=parent.WEIGHT_DECAY, fused=True
    )
    rows = []
    window = torch.empty((parent.BLOCK, len(NAMES)), device=device)
    torch.cuda.synchronize()
    started = perf_counter()
    for i in range(course.STEPS):
        batch = course.sample(bank, ix[i], alternate[i], rng)
        ref, q = batch[:2]
        target = canonical[ix[i]]
        lr = course.rate(i + 1)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = relations.objective(net, q, ref, target, arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), parent.CLIP, foreach=True)
        optimizer.step()
        window[i % parent.BLOCK] = torch.cat((metrics, norm.detach().reshape(1)))
        if (i + 1) % parent.BLOCK == 0:
            draw = sha256(rng.get_state().cpu().numpy().tobytes())
            for x in batch:
                draw.update(x.cpu().numpy().tobytes())
            reference = old["log"][len(rows)]
            assert (
                reference["draw"] == draw.hexdigest()
                and reference["step"] == i + 1
                and reference["lr"] == lr
            )
            vals = window.cpu().numpy().astype(np.float64)
            if not np.isfinite(vals).all():
                raise ArithmeticError(f"nonfinite update by {i+1}")
            entry = dict(
                step=i + 1,
                lr=lr,
                draw=draw.hexdigest(),
                elapsed=perf_counter() - started,
                **dict(zip(NAMES, vals.mean(0).tolist(), strict=True)),
            )
            rows.append(entry)
            print(
                seed,
                arm,
                i + 1,
                "seconds",
                round(entry["elapsed"], 3),
                "train",
                round(entry["sample_accuracy"], 5),
                flush=True,
            )
    torch.cuda.synchronize()
    common = perf_counter() - started
    assert len(rows) == len(old["log"]) == 24
    net.eval()
    assert all(v.isfinite().all() for v in parent.state(net).values())
    destination.parent.mkdir(exist_ok=True, parents=True)
    buf = save(parent.state(net))
    pin = sha256(buf).hexdigest()
    with destination.open("xb") as f:
        f.write(buf)
    loaded = miniature.load_encoder(destination, pin)
    assert parent.digest(loaded) == parent.digest(net)
    folded = loaded.folded()
    with torch.inference_mode():
        x = torch.tensor(images[:32, 0], dtype=torch.float32) / 255
        left = loaded(x)
        right = folded(x)
        gap = float((left - right).abs().max())
        assert gap < 2e-5 and bool(left.isfinite().all())
    return dict(
        seed=seed,
        arm=arm,
        ids_views=order,
        weights=pin,
        bytes=len(buf),
        initial=init,
        unfolded=counts(loaded),
        folded=counts(folded),
        folding_first32=gap,
        observations=course.BATCH * course.STEPS,
        alternates=int((v != 0).sum()),
        setup=started - t,
        optimization=common,
        log=rows,
    )


def main(pin, arm, value):
    t = perf_counter()
    parent.check_limit()
    seed = int(value)
    report, target = paths(arm, seed)
    if report.exists() or target.exists():
        raise FileExistsError(target)
    header = config(pin)
    with parent.job(0.72) as gpu:
        parent.only_gpu(gpu)
        first = parent.energy(gpu.gpus)
        result = train(gpu.device, header["controls"]["preparation"], arm, seed, target)
        end = parent.energy(gpu.gpus)
        assert config(pin) == header
        cost = parent.resources(t)
        assert cost["allocated"] < 18 * 2**30 and not cost["swap"] and cost["wall_seconds"] < 5400
        write(report, dict(config=header, **result, cost=cost, energy_mJ=[first, end]))
        print(sha(report), result["weights"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
