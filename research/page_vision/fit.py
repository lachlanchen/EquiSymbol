"""Train the four optical comparisons with identical schedules and masks."""

from hashlib import sha256
import sys
import numpy as np
import torch
from safetensors.torch import save, load_file
from . import study as h, batches as a, training as t
from .study import c, ENERGY


def verify(matrix, course):
    summaries = []
    ref = course.data["course"]["train"]
    assert matrix.shape == (a.PASSES, course.limit, len(t.LOG))
    assert np.isfinite(matrix).all()
    for i, epoch in enumerate(matrix):
        index = np.arange(len(epoch)) + 1 + i * course.limit
        assert np.array_equal(epoch[:, 0], index)
        rate = np.array([a.rate(s, course.steps) for s in index], np.float32)
        assert np.array_equal(rate, epoch[:, 1])
        count = epoch.astype(np.float64).sum(axis=0)
        n_ok, n_loss, n_hide, n_total, n_assigned = map(int, count[5:10])
        assert n_total == ref["sites"] and n_assigned == ref["labels"]
        assert 0 < n_hide < n_total and n_assigned - n_hide <= n_loss <= n_assigned
        summaries.append(
            dict(
                epoch=i + 1,
                sites=n_total,
                assigned=n_assigned,
                training=n_loss,
                hidden=n_hide,
                correct=n_ok,
                accuracy=n_ok / n_loss,
                mean_loss=float(epoch[:, 2].mean()),
                mean_ce=float(epoch[:, 3].mean()),
                mean_prediction=float(epoch[:, 4].mean()),
                max_norm=float(epoch[:, -1].max()),
            )
        )
    return summaries


def main(preflight, arm, *prior):
    assert arm in h.ARMS and len(prior) == int(arm != h.ARMS[0])
    tick, b = h.start(
        arm,
        *h.model_code(),
        h.path("collect"),
        h.path("preflight"),
        h.R / "training.py",
        h.R / "fit.py",
        gpu=True,
    )
    rec = h.record("preflight", preflight)
    control = h.record("local", prior[0]) if prior else None
    assert rec["verified"] and rec["batch"] == a.COUNT
    torch.set_float32_matmul_precision("highest")
    before = ENERGY.energy()
    started = t.now()
    course = t.Course(rec["collect"])
    run = t.Fit(course, arm)
    assert (
        run.initial == rec["initial"]
        and course.digest == rec["plan"]
        and course.steps == rec["steps"]
    )
    assert t.count(run.model) == rec["arms"][arm]["counts"]
    ready = t.now()
    print("loaded", arm, course.steps, round(ready - started, 2), flush=True)
    checkpoints = []
    history = []
    plan = sha256()
    for epoch, order in enumerate(course.indices):
        logs = []
        masks = []
        for batch in order.split(a.COUNT):
            record, mask = run.update(course.batch(batch))
            if run.step == 1:
                assert rec["mask"] == c.digest(mask.cpu().numpy().tobytes())
            logs.append(record)
            masks.append(mask.flatten())
            if run.step % 1500 == 0:
                x = torch.stack(logs[-512:]).cpu().numpy()
                assert np.isfinite(x).all()
                print(
                    run.step,
                    round(t.now() - ready, 1),
                    round(float(x[:, 2].mean()), 5),
                    round(float(x[:, 5].sum() / x[:, 6].sum()), 4),
                    flush=True,
                )
        plan.update(np.packbits(torch.cat(masks).cpu().numpy()).tobytes())
        history.append(torch.stack(logs).cpu().numpy())
        checkpoints.append(
            dict(
                pass_number=epoch + 1,
                time=t.now() - ready,
                sha=t.fingerprint(run.model),
            )
        )
    trained = t.now()
    assert run.step == course.steps
    model = run.model.eval()
    log = np.stack(history)
    summaries = verify(log, course)
    mask = plan.hexdigest()
    if control:
        assert (control["preflight"], control["plan"], control["mask"]) == (
            preflight,
            course.digest,
            mask,
        )
        for x, y in zip(control["epochs"], summaries, strict=True):
            for f in ["sites", "assigned", "training", "hidden"]:
                assert x[f] == y[f]
    temperatures = t.calibrate(model, course)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert run.initial != t.fingerprint(model) == checkpoints[-1]["sha"]
    tensor = arm + ".safetensors"
    ledger = arm + ".npy"
    raw = save(
        {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    )
    key = c.digest(raw)
    files = {
        tensor: c.install(h.W / tensor, lambda f: f.write(raw)),
        ledger: c.install(h.W / ledger, lambda f: np.save(f, log, allow_pickle=False)),
    }
    assert files[tensor] == key and np.array_equal(
        log, np.load(h.W / ledger, allow_pickle=False)
    )
    restored, _, _ = t.initialize(arm, course.reference)
    restored.load_state_dict(load_file(h.W / tensor), strict=True)
    assert t.fingerprint(restored) == checkpoints[-1]["sha"]
    with torch.no_grad():
        batch = course.first()
        query, _ = model(batch[0], batch[2])
        replay, _ = restored.eval()(batch[0], batch[2])
        assert torch.equal(query, replay)
    extra = t.now()
    cost = ENERGY.measure(before)
    assert cost["allocated"] < 23 << 30
    print("calibration", arm, temperatures, flush=True)
    h.finish(
        arm,
        tick,
        b,
        preflight=preflight,
        control=prior[0] if prior else None,
        collect=rec["collect"],
        initial=run.initial,
        plan=course.digest,
        steps=course.steps,
        batch=a.COUNT,
        pass_time=checkpoints,
        mask=mask,
        parameters=t.count(model),
        epochs=summaries,
        temperature=temperatures,
        load_s=ready - started,
        fit_s=trained - ready,
        calibration_delivery_s=extra - trained,
        files=files,
        bytes=len(raw),
        terms=t.LOG,
        board=cost,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
