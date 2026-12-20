"""Authenticated local model and bounded single-device measurements."""

from contextlib import contextmanager
from importlib.metadata import version
from time import perf_counter

import torch

from research.printed_questions import emit, prepare as pp
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import common as c

DEVICE_CODE = (
    "research/stream_runtime.py",
    "research/train_stream_corpus.py",
    "research/printed_questions/prepare.py",
    "research/printed_questions/emit.py",
    c.R / "device.py",
    c.M / "network.py",
    c.M / "prompt.py",
    c.M / "surface.py",
    "equisymbol/visible_reply.py",
    "radial/stream_visible_law.py",
    "radial/stream_actions.py",
    "radial/stream_tape.py",
    "radial/stream_visual_slots.py",
)
GIB = 1 << 30
PLAN = c.E / "method.md"


def bind(pin):
    c.check(PLAN, pin)
    return {**c.common(), **c.pins(DEVICE_CODE), str(PLAN): pin}


def tick():
    torch.cuda.synchronize()
    return perf_counter()


def difference(a, b):
    if not a.get("boards") or not b.get("boards"):
        return None
    x, y = a["boards"][0], b["boards"][0]
    if x["uuid"] != y["uuid"] or y["millijoules"] < x["millijoules"]:
        raise ValueError("Unmatched power counters")
    return (y["millijoules"] - x["millijoules"]) * 1e-3


@contextmanager
def open_reader(cost):
    t = perf_counter()
    run_versions = {
        p: version(p)
        for p in ("torch", "transformers", "safetensors", "numpy", "pillow")
    }
    with job(0.78) as run:
        assert len(run.gpus) == 1
        initial = energy(run.gpus)
        before = perf_counter()
        files = pp.release.verified()
        took = perf_counter() - before
        before = tick()
        proc = pp.processor()
        model, stats = emit.restore(proc, run.device)
        trunk = model.model
        assert files["model.safetensors"]["sha256"] == stats["sha256"]
        assert (
            model.lm_head.weight.data_ptr()
            == trunk.language_model.embed_tokens.weight.data_ptr()
        )
        assert trunk.dtype == torch.bfloat16 and len(trunk.language_model.layers) == 28
        after = tick()
        cost.update(
            base=stats,
            revision=pp.release.REV,
            versions=run_versions,
            device=torch.cuda.get_device_name(),
            verify_s=took,
            load_s=after - before,
            prepare_s=after - t,
        )
        yield trunk
        elapsed = tick() - after
        final = energy(run.gpus)
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 * GIB:
            raise MemoryError("Outside allocation envelope")
        cost.update(
            operation_s=elapsed,
            allocated_peak=peak,
            reserved_peak=torch.cuda.max_memory_reserved(),
            initial=initial,
            final=final,
            whole_board_j=difference(initial, final),
        )
