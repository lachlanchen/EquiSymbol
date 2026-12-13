"""Observe retained handwriting with the existing, unchanged printed camera."""

from __future__ import annotations

import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file, load_file

from radial.stream_optical_words import OpticalReader
from radial.stream_typebank import embed
from research import prepare_stream_hands as source
from research.train_stream_reading_layer import dependencies
from research.emit_stream_excerpts import bound
from research.stream_runtime import job
from research.stream_legend import read, write, sha

OUT = source.HERE / "observations.json"
FILE = source.LOCAL / "hand.safetensors"
SCRIPT = "research/observe_stream_hands.py"


def binding():
    return dependencies() | {
        str(p): sha(p)
        for p in (
            SCRIPT,
            source.CARD,
            source.BASE,
            source.PLAN,
            source.SCRIPT,
            "radial/stream_typebank.py",
            "radial/stream_optical_words.py",
            "research/emit_stream_excerpts.py",
            "research/stream_foreign_features.py",
        )
    }


def checked(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Use an authenticated camera cache")
    v = read(OUT)
    assert __debug__ and v["bindings"] == binding() and sha(FILE) == v["views"]
    assert sha(source.CARD) == v["source"] and not v["cost"]["swap"]
    assert v["n"] == read(source.CARD)["records"] and v["n"] > 0
    return v


def observe(camera, planes):
    if planes.dtype != np.uint8 or planes.ndim != 2 or planes.shape[1] != source.BYTES:
        raise ValueError("Invalid camera input")
    full = torch.from_numpy(planes[:, :256].copy()).float() / 255
    focus = embed(camera, planes[:, 256:].reshape(-1, 48, 48).copy())
    return torch.cat([focus, full], dim=1).half()


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    assert not OUT.exists() and not FILE.exists() and not FILE.with_suffix(".partial").exists()
    fixed = binding()
    material = source.verified(pin)
    n = material["records"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with job(0.76) as run:
        assert run.world == 1 and "4090" in torch.cuda.get_device_name()
        eye = OpticalReader.load(source.SELECTION, device=run.device)
        assert eye.alphabet == source.alphabet() and eye.layer.mode == "field"
        output = torch.empty((n, 384), dtype=torch.float16)
        start = perf_counter()
        with (source.FOLDER / "planes.bin").open("rb") as f:
            for j in range(0, n, 4096):
                data = np.frombuffer(f.read(source.BYTES * 4096), dtype="u1").reshape(-1, source.BYTES)
                output[j : j + len(data)] = observe(eye.camera, data)
                if j % 131072 == 0:
                    print("observed", j, round(perf_counter() - t, 1), flush=True)
            assert not f.read(1)
        seconds = perf_counter() - start
        for chunk in output.split(4096):
            assert (
                torch.isfinite(chunk).all() and chunk[:, 128:].min() >= 0 and chunk[:, 128:].max() <= 1
            )
        tmp = FILE.with_suffix(".partial")
        save_file({"observations": output}, str(tmp))
        assert torch.equal(load_file(str(tmp))["observations"], output)
        fixed_after = binding()
        assert fixed_after == fixed
        result = dict(
            bindings=fixed,
            source=pin,
            n=n,
            views=sha(tmp),
            duration=seconds,
            bytes=tmp.stat().st_size,
            device=torch.cuda.get_device_name(),
            cost=bound(t),
        )
        tmp.rename(FILE)
        write(OUT, result)
        print("terminal", sha(OUT), result["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
