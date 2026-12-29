"""One visual reader per full course, with fixed page order and final-only restore."""

from hashlib import sha256
from time import perf_counter
import numpy as np
import sys
import torch
from safetensors.torch import save

from . import study as s, learn as k
from .learn import u
from .study import c, z, ENERGY


def main(ready, kind, control=None):
    assert kind in s.ARMS and bool(control) == (kind == "coupled")
    other = [s.path("independent")] if control else []
    pre = s.read("preflight", ready)
    assert pre["verified"] and pre["roster"] == s.ROSTER
    stamp = pre["scopes"][kind]
    if control:
        earlier = s.read("independent", control)
        assert earlier["verified"] and earlier["ready"] == ready
    key = k.filename(kind)
    assert not (s.W / key).exists()
    t, b = s.start(
        kind,
        s.R / "preflight.py",
        s.path("preflight"),
        s.R / "train.py",
        *other,
        *s.training(),
        gpu=True,
    )
    before = ENERGY.energy()
    old, config, _ = s.sources()
    data = u.Data(pre["streams"])
    runner = k.Session(kind, config)
    assert (
        runner.start == stamp["start"]
        and stamp["discarded"]
        and stamp["counts"] == runner.counts
    )
    passes = list(u.schedule(data.lengths, config["budget"]))
    assert [len(v) for v in passes] == config["steps"]
    total = old["steps"]
    at = 0
    clock = perf_counter()
    batches = sha256()
    logs = []
    probes = []
    epochs = []
    for epoch, groups in enumerate(passes):
        viewed = bool(epoch % 2)
        buffer = []
        count = sites = 0
        for idx, group in enumerate(groups):
            batches.update(np.asarray([epoch, len(group), *group], "<i4").tobytes())
            info = data.group(group, viewed, "cuda")
            at += 1
            count += len(group)
            sites += int(data.lengths[group, int(viewed)].sum())
            stats, hidden = runner.step(info, at, total)
            buffer.append(stats)
            if idx == 0 or idx + 1 == len(groups) or idx % 400 == 0:
                probe = [
                    at,
                    c.digest(hidden.cpu().numpy().tobytes()),
                    c.digest(info.data.page.cpu().numpy().tobytes()),
                ]
                assert probe == old["probes"][len(probes)]
                probes.append(probe)
            if len(buffer) >= 125 or at == 1 or idx + 1 == len(groups):
                d = k.metrics(buffer)
                logs.append(
                    dict(
                        step=at,
                        epoch=epoch,
                        peak=torch.cuda.max_memory_allocated(),
                        seconds=perf_counter() - clock,
                        **d,
                    )
                )
                print(
                    kind,
                    at,
                    round(d["mean"]["path"], 6),
                    round(d["mean"]["total"], 6),
                    round(logs[-1]["seconds"], 2),
                    flush=True,
                )
                buffer.clear()
        row = dict(epoch=epoch, photograph=viewed, sites=sites, questions=count)
        assert row == old["epochs"][epoch]
        epochs.append(row)
    mask = k.mask_digest(runner)
    groups = batches.hexdigest()
    assert epochs == old["epochs"] and at == total and groups == old["groups"]
    assert mask == old["mask_final"] and probes == old["probes"]
    dataset = [data.group([0], flag, "cuda") for flag in (False, True)]
    expected = [k.example(runner.model, x) for x in dataset]
    final = u.digest(runner.model)
    assert final != runner.start
    weights = {
        name: value.detach().cpu().contiguous()
        for name, value in runner.model.state_dict().items()
    }
    assert all(torch.isfinite(x).all() for x in weights.values())
    state = c.install(s.W / key, lambda f: f.write(save(weights)))
    files = {key: state}
    restored = k.restored(dict(stage=kind, files=files, final=final))
    for sample, actual in zip(dataset, expected, strict=True):
        assert all(
            torch.equal(x, y)
            for x, y in zip(k.example(restored, sample), actual, strict=True)
        )
    board = ENERGY.measure(before)
    peak = torch.cuda.max_memory_allocated()
    assert peak < 23 * 2**30
    s.finish(
        kind,
        t,
        b,
        verified=True,
        ready=ready,
        control=control,
        steps=at,
        peak=peak,
        initial=runner.initial,
        start=runner.start,
        final=final,
        counts=runner.counts,
        seed=z.SEED,
        files=files,
        bytes=(s.W / key).stat().st_size,
        board=board,
        epochs=epochs,
        groups=groups,
        probes=probes,
        mask_final=mask,
        streams=pre["streams"],
        logs=logs,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
