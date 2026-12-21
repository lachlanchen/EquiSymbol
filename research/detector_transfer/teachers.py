"""Fit the four three-fold observers with the original detector objective."""

import sys
import cv2
import torch
from safetensors.torch import load_file
from research import stream_runtime
from research.follow_ink import machine
from research.amount_reader import fit, teach as t
from . import folds, study as s
from .study import c

PLAN = fit.Plan(6400, 16, 0.0022)


def configure():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False)
    cv2.setNumThreads(1)


def setup(pin):
    record, b = s.read("folds", pin)
    info, base = folds.register()
    assert all(record[k] == v for k, v in info.items())
    assert base.items() <= b.items()
    return record, b | s.bind(s.R / "teachers.py")


def model(name, device):
    torch.manual_seed(s.SEED)
    return fit.make(name).train().to(device, memory_format=torch.channels_last)


def fit_one(data, rows, ids, job):
    net = model("detector", job.device)
    labels = [rows[i] for i in ids]
    g, categories = t.index(labels, job.device)
    view = data.index_select(0, torch.as_tensor(ids, device=job.device))
    step, n, props = fit.point_batches(view, g, categories)
    props["exposure"] = s.signature(ids)
    return fit.learn("detector", net, job, step, n, props, PLAN)


def check(key, pin, folds_pin):
    out, b = s.read(key, pin)
    if (
        key not in s.TEACHERS
        or out["folds"] != folds_pin
        or out["steps"] != PLAN.n
        or out["omitted"] != int(key[-1])
    ):
        raise ValueError("Wrong teacher")
    net = fit.make("detector")
    net.load_state_dict(load_file(c.check(s.weight(key), out["weights"])), strict=True)
    return net.eval().requires_grad_(False), out, b


def main(key, pin):
    if key not in s.TEACHERS:
        raise ValueError(key)
    start = s.begin(key, True)
    k = s.TEACHERS.index(key)
    f, b = setup(pin)
    configure()
    if s.weight(key).exists():
        raise FileExistsError(key)
    with stream_runtime.job(0.94) as job:
        assert job.gpus == (0,)
        first = machine.sample(0)
        pages, rows, h = t.data(s.SOURCE, job.device)
        ids = folds.trainset(rows, folds.assign(rows), k)
        assert s.signature(ids) == f["split"][str(k)]["fit_sha"]
        packet, history = fit_one(pages, rows, ids, job)
        torch.cuda.synchronize()
        last = machine.sample(0)
        gpu = job.usage()
    c.verify(b | h)
    pin_weights = c.install(s.weight(key), lambda fd: fd.write(packet))
    assert pin_weights == c.digest(packet)
    net = fit.make("detector")
    net.load_state_dict(load_file(s.weight(key)), strict=True)
    s.publish(
        key,
        start,
        b | h,
        folds=pin,
        train=len(ids),
        omitted=k,
        initial_seed=s.SEED,
        weights=pin_weights,
        bytes=len(packet),
        gpu=gpu,
        energy=[first, last],
        board_j=machine.consumed(first, last),
        **history,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
