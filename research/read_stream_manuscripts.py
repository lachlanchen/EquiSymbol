"""Evaluate the original vertical reader and the four registered controls.

Use the same CPU camera that supplies the intermediate layer to a user.
After materializing the balanced stream, place only the frozen font
encoder on the accelerator for all five readings. Keep original scores
on CPU. Never reuse a reading unless both parameters and geometry match.
"""

from __future__ import annotations

from hashlib import sha256
import sys
import time

import cv2
import torch

from radial.stream_manuscript import Manuscript, type_reader
from research import emit_stream_manuscripts as emit
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows
from research.stream_runtime import job
from research.stream_writing_draws import limits, resources


def pins():
    path = emit.PUB / "inputs.json"
    assert sha(path) == "2543fe027cfea65a6d3f363d3ed22a2a6fe3b19fda1aa981c05632d332bc963a"
    assert read(path)["dependencies"] == emit.dependencies()
    return {
        p: sha(p)
        for p in (
            "research/read_stream_manuscripts.py",
            "research/stream_runtime.py",
            "research/stream_writing_draws.py",
            "radial/stream_atlas.py",
            str(path),
        )
    }


def verified(pin):
    info, rows = emit.restore(pin)
    assert info["accelerator"] == pins() and info["resources"]["swap"] == 0
    assert len(info["resources"]["device"]) == 1 and info["resources"]["device"][0]["peak"] < 16 * 2**30
    return info, rows


@torch.inference_mode()
def run(choice):
    t = time.perf_counter()
    c = limits()
    assert __debug__ and int((c / "memory.max").read_text()) <= 12 * 2**30
    assert not emit.FREEZE.exists() and not emit.ROWS.exists()
    code = pins()
    info, fit = emit.selection.verify(choice)
    options = info["decision"]["arms"]
    assert tuple(options) == emit.ARMS
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.62) as gpu:
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        joints = emit.channels()
        bank = type_reader(emit.original())
        bank.encoder.net.to(gpu.device)
        models = {}
        for k in options.values():
            if tuple(k) not in models:
                models[tuple(k)] = Manuscript.load(
                    emit.model_file(k[0]), fit["states"][str(k[0])], emit.selection.policy(*k[1:])
                )
        init = time.perf_counter() - t
        all_rows = []
        kept = set()
        took = {}
        for (m, b, _), source in zip(emit.inputs(), emit.roster(), strict=True):
            assert all(m[k] == v for k, v in source.items())
            page = emit.open_page(b)
            rs = {}
            done = {}
            for arm, settings in options.items():
                key = tuple(settings)
                if key not in done:
                    rec = emit.collect(page, models[key], bank, joints)
                    done[key] = rec
                    kept.add(rec["transfer"]["native"]["sha"])
                    for name, duration in rec["times"].items():
                        took[name] = took.get(name, 0.0) + duration
                rs[arm] = done[key]
            all_rows.append(dict(input=source, size=page.size, results=rs))
            if not len(all_rows) % 8:
                print("images", len(all_rows), len(kept), round(time.perf_counter() - t, 2), flush=True)
        stats = resources(gpu, c, t)
        assert stats["swap"] == 0 and torch.cuda.max_memory_allocated() < 16 * 2**30
        assert code == pins() and len(all_rows) == 160 and sha(emit.selection.CALIBRATION) == choice
        write(
            emit.FREEZE,
            dict(
                bindings=emit.dependencies(),
                accelerator=code,
                choice=choice,
                options=options,
                calls=len(all_rows) * len(models),
                distinct=len(kept),
                reading="frozen font features on CUDA in FP32, CPU scores",
                alphabet=len(bank.symbols),
                symbols=sha256(bank.symbols.encode()).hexdigest(),
                records=save_rows(emit.ROWS, all_rows),
                resources=stats,
                init=init,
                phases=took,
            ),
        )
        verified(sha(emit.FREEZE))
        print(sha(emit.FREEZE), len(kept), stats, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
