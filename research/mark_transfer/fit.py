"""One paired pass with a resumable, private joint optimizer state."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import sys
import time

import torch
from safetensors import torch as safe

from . import learn as u, study as h
from .study import c, s

RESTART = "paired.pt"
LOG = "updates.gz"
PERIOD = 16


def save_path(k):
    if k not in u.ARMS:
        raise ValueError(k)
    return k + ".safetensors"


def sync(folder):
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def snapshot(path, changes, stamp, logs, segments):
    """Replace in one directory, only between joint updates."""
    target = Path(path)
    state = dict(
        stamp=stamp,
        logs=logs,
        segments=segments,
        status=u.status(changes),
        models={k: v.state_dict() for k, (v, _) in changes.items()},
        optimizers={k: a.state_dict() for k, (_, a) in changes.items()},
    )
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, target)
            sync(target.parent)
        finally:
            tmp.unlink(missing_ok=True)


def restore(path, changes, stamp, *, required=None):
    p = Path(path)
    if not p.exists() and required is None:
        return [], []
    if required is None or p.is_symlink():
        raise ValueError("Specify the digest of the prior joint state")
    saved = torch.load(c.check(p, required), map_location="cpu", weights_only=True)
    if saved["stamp"] != stamp:
        raise ValueError("Incompatible course or code")
    for k, (v, a) in changes.items():
        v.load_state_dict(saved["models"][k], strict=True)
        a.load_state_dict(saved["optimizers"][k])
        for param in v.parameters():
            slot = a.state[param]
            assert slot["step"].item() == len(saved["logs"])
            assert all(
                torch.isfinite(slot[key]).all() for key in ("exp_avg", "exp_avg_sq")
            )
    assert u.status(changes) == saved["status"]
    logs = saved["logs"]
    assert logs and saved["segments"][-1]["stop"] == len(logs)
    return logs, saved["segments"]


def check_order(data, logs):
    for step, r in enumerate(logs, 1):
        ix = data.part(step)
        assert (r["step"], r["first"], r["stop"], r["turns"]) == (
            step,
            ix.start,
            ix.stop,
            len(ix),
        )
        assert r["labels"] == sum(len(data.turns[i]["y"]) for i in ix)
        assert r["lr"] == u.PEAK * u.fraction(step, data.steps)
        assert r["vector_lr"] == u.VECTOR_PEAK * u.fraction(step, data.steps)
        assert r["seconds"] > 0 and all(
            0 <= r[k]["correct"] <= r["labels"] for k in u.ARMS
        )
    if len(logs) == data.steps:
        assert (
            sum(r["labels"] for r in logs) == data.labels and logs[-1]["stop"] == data.n
        )


def release(key, delta):
    name = save_path(key)
    blob = safe.save(
        {k: v.detach().cpu().contiguous() for k, v in delta.state_dict().items()}
    )
    path = h.W / name
    if not path.exists():
        c.install(path, lambda f: f.write(blob))
    pin = c.digest(blob)
    actual = safe.load_file(c.check(path, pin))
    assert u.learn.digest(actual) == u.learn.digest(delta.state_dict())
    assert all(t.isfinite().all() for t in actual.values())
    return name, pin


def summarize(logs, key):
    n = sum(r["turns"] for r in logs)
    g = sum(r["labels"] for r in logs)
    return dict(
        turns=n,
        positions=g,
        mean_ce=sum(r[key]["ce"] * r["turns"] for r in logs) / n,
        per_action_ce=sum(r[key]["nats"] for r in logs) / g,
        correct=sum(r[key]["correct"] for r in logs),
        clipped=sum(r[key]["norm"] > 1 for r in logs),
    )


def segment(tick, energy, first, stop):
    return dict(first=first, stop=stop, cost=c.cost(tick), measured=s.measure(energy))


def main(pin, resume=None):
    t, b = h.start(
        "fit", h.R / "fit.py", h.path("preflight"), *u.dependencies(), gpu=True
    )
    before = h.read("preflight", pin)
    assert before["reset"] and before["recompute"]
    data = u.Course(before["views"])
    assert data.n == before["course"] >= 7000 and before["order"] == data.order
    stamp = dict(code=b, preflight=pin, order=data.order)
    energy = s.energy()
    path = h.W / RESTART
    with u.opened() as writer, data.open() as album:
        assert writer.about == before["system"]
        params = u.fresh(writer.net.model, writer.net.device)
        initial = u.status(params)
        assert initial == before["initial"]
        logs, segments = restore(path, params, stamp, required=resume)
        check_order(data, logs)
        first = len(logs)
        previous = sum(r["cost"]["wall_s"] for r in segments)
        if first:
            print("verified restart", resume, first, previous, flush=True)
        for i in range(first + 1, data.steps + 1):
            dt = u.now()
            r = u.train_step(writer, params, data, album, i, recompute=True)
            r["seconds"] = u.now() - dt
            if i <= 2:
                for key in u.ARMS:
                    assert r[key] == before["updates"][i - 1][key], (
                        i,
                        key,
                        r[key],
                        before["updates"][i - 1][key],
                    )
            logs.append(r)
            if i % PERIOD == 0 or i == data.steps:
                meta = segment(t, energy, first, i)
                snapshot(path, params, stamp, logs, segments + [meta])
                print(
                    i,
                    data.steps,
                    r["stop"],
                    round(time.perf_counter() - t[0], 1),
                    "s",
                    round(r["image"]["ce"], 5),
                    round(r["field"]["ce"], 5),
                    round(r["field"]["rms"], 5),
                    meta["measured"]["allocated"],
                    flush=True,
                )
            if previous + time.perf_counter() - t[0] > 28750:
                raise TimeoutError("Combined fit budget")
        check_order(data, logs)
        finals = u.status(params)
        assert all(finals[k]["digest"] != initial[k]["digest"] for k in u.ARMS)
        files = dict(release(k, delta) for k, (delta, _) in params.items())
        files[RESTART] = c.sha(path)
        measured = s.measure(energy)
        segments.append(
            dict(first=first, stop=len(logs), cost=c.cost(t), measured=measured)
        )
        del params
    if not (h.W / LOG).exists():
        c.rows(h.W / LOG, logs)
    files[LOG] = c.sha(h.W / LOG)
    assert list(c.consume(h.W / LOG, files[LOG])) == logs
    summary = {
        k: dict(
            all=summarize(logs, k),
            first32=summarize(logs[:32], k),
            last32=summarize(logs[-32:], k),
        )
        for k in u.ARMS
    }
    h.publish(
        "fit",
        t,
        b,
        preflight=pin,
        views=before["views"],
        order=before["order"],
        course=data.n,
        labels=data.labels,
        steps=data.steps,
        tokens=sum(r["positions"] for r in logs),
        system=before["system"],
        initial=initial,
        models=finals,
        measured=measured,
        segments=segments,
        training_s=sum(r["seconds"] for r in logs),
        restart=resume,
        files=files,
        summary=summary,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
