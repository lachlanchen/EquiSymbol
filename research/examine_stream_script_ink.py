"""Read every held image once with each terminal encoder, before using any label."""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import load_file

from research import examine_stream_hands as old, train_stream_script_ink as fit
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, write, read
from research.emit_stream_excerpts import bound
from research.stream_runtime import job
from research.train_stream_corpus import energy
from radial.stream_script_ink import Ink, ARMS

HERE = fit.plan.HERE
LOCAL = fit.plan.PRIVATE
OUT = HERE / "isolated-freeze.json"
OUTPUT = LOCAL / "individual.jsonl.gz"
SCRIPT = "research/examine_stream_script_ink.py"
BASE = "47b92a444a0fbf7bda68b3dfdbe039067f33edb4996edb97c6cfe5d107e1557b"


def reader(arm, device):
    m = Ink(arm)
    m.load_state_dict(load_file(str(fit.paths(arm)[1])), strict=True)
    return m.eval().to(device)


def fixed(a, b):
    r, s = fit.networks(a, b)
    assert sha(old.OUT) == BASE and sha(old.SCRIPT) == read(old.OUT)["script"]
    return dict(
        script=sha(SCRIPT),
        baseline=BASE,
        models=dict(zip(ARMS, (a, b))),
        parameters=dict(zip(ARMS, (r["parameters"], s["parameters"]))),
        source=fit.plan.MATERIAL,
    )


def check(h):
    if not __debug__ or sha(OUT) != h:
        raise ValueError("Use the isolated release")
    r = read(OUT)
    a, b = (r["bindings"]["models"][arm] for arm in ARMS)
    assert r["bindings"] == fixed(a, b) and r["ledger"] == sha(OUTPUT)
    return r


@torch.inference_mode()
def trial(eye, pixels):
    table = eye.directions()
    out = []
    for i in range(0, len(pixels), 512):
        idx, p, styles = eye.predict(pixels[i : i + 512], directions=table)
        out.append(torch.cat((idx[:, None].float(), p[:, None], styles), dim=1))
    values = torch.cat(out).cpu().numpy()
    assert np.isfinite(values).all() and values.shape == (130024, 5)
    assert np.allclose(values[:, 2:].sum(1), 1.0, rtol=1e-6)
    return values


def records(names, values):
    for i, k in enumerate(names):
        r = {arm: [int(v[i, 0]), *[float(p) for p in v[i, 1:]]] for arm, v in values.items()}
        yield dict(**k, readings=r)


def main(a, b):
    start = perf_counter()
    if OUT.exists() or OUTPUT.exists():
        raise FileExistsError("Keep the original readings")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    bind = fixed(a, b)
    prior = read(old.OUT)
    names, both = old.inputs()
    assert len(names) == prior["n"] and sha256(both).hexdigest() == prior["pixels_sha256"]
    with job(0.76) as dev:
        power = energy(dev.gpus)
        pixels = torch.from_numpy(both).to(device=dev.device)
        values = {}
        times = {}
        for arm in ARMS:
            eye = reader(arm, dev.device)
            torch.cuda.synchronize()
            tick = perf_counter()
            values[arm] = trial(eye, pixels)
            times[arm] = perf_counter() - tick
            print("observed", arm, len(values[arm]), times[arm], flush=True)
            del eye
        end = energy(dev.gpus)
        assert fixed(a, b) == bind
        ledger = save_rows(OUTPUT, records(names, values))
        result = dict(
            bindings=bind,
            n=len(names),
            ledger=ledger,
            pixels_sha256=prior["pixels_sha256"],
            seconds=times,
            columns=["label", "confidence", "print", "EMNIST", "history"],
            energy_before=power,
            energy_after=end,
            cost=bound(start),
        )
    write(OUT, result)
    print("terminal", sha(OUT), result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
