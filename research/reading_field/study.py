"""Single-card operation with published receipts and private page records."""

from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
import os

import torch

from equisymbol import setup_reader
from equisymbol.visual_dialogue import reading_field as model
from research.follow_ink import machine
from research.stream_runtime import job
from research.visual_dialogue import common as c

from . import fetch
from .material import OUT as E, HOME as HOME, SOURCE as R, STORE as STORE

M = Path("equisymbol/visual_dialogue")
WEIGHTS = Path("models/glyph-stream/reading-field")
TRAIN_COUNT = 4096
TEST_COUNT = 2801
FRACTION = 0.94
CODE = (
    "equation.md",
    "material.json",
    "source.json",
    "infographics.json",
    "proof.json",
    "protocol.md",
    "material.md",
    "principle.md",
)
ALGO = (
    "study",
    "material",
    "validation",
    "fetch",
    "preview",
    "observations",
    "train",
    "emit",
    "audit",
    "mark",
)
NOW = machine.now


def bind():
    return c.pins(
        [
            *(E / f for f in CODE),
            *(R / (k + ".py") for k in ALGO),
            R / "__init__.py",
            M / "reading_field.py",
            M / "session.py",
            M / "ink.py",
            c.R / "responses.py",
            *machine.FILES,
            "equisymbol/visual_trace.py",
            setup_reader.base.ASSETS.relative_to(setup_reader.base.HOME),
        ]
    )


def original(pin):
    data = c.read(E / "material.json", pin)
    c.verify(data["bindings"])
    assert (
        data["summary"]["training"] == TRAIN_COUNT
        and data["summary"]["transfer"] == TEST_COUNT
    )
    return data


def label(scale, stage):
    if scale not in model.ORDER:
        raise ValueError("Unknown size")
    return stage + "-" + scale


def read(name, pin):
    x = c.read(E / (name + ".json"), pin)
    if x["stage"] != name:
        raise ValueError("Wrong receipt")
    c.verify(x["bindings"])
    return x


def begin(name, *, cuda):
    stamp = c.start()
    cost = c.cost(stamp)
    if int(cost["memory.max"]) > ((20 if cuda else 8) << 30):
        raise RuntimeError("Memory admission")
    if not cuda and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("CPU-only check")
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    return stamp


def publish(name, data, start, bound, *more):
    c.verify(bound)
    digest = c.save(
        E / (name + ".json"),
        dict(stage=name, **data, cost=c.cost(start), bindings=bound | c.pins(more)),
    )
    print(name, digest, round(c.cost(start)["wall_s"], 3), flush=True)


def folder(scale):
    if scale == "2b":
        root = setup_reader.base.ROOT
        setup_reader.verify(root)
        return root, setup_reader.base.REV
    if scale != "8b":
        raise ValueError("Missing backbone")
    release = fetch.spec()
    for name, rec in release["files"].items():
        fetch.verify(fetch.SOURCE / name, rec)
    return fetch.SOURCE, release["revision"]


def dtype_guard():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


@contextmanager
def device(meta):
    with job(FRACTION) as run:
        if len(run.gpus) != 1:
            raise ValueError("One card only")
        dtype_guard()
        idx = run.gpus[0]
        first = machine.sample(idx)
        start = NOW()
        meta.update(
            device=torch.cuda.get_device_name(),
            allocator_fraction=FRACTION,
            versions={
                k: version(k)
                for k in ("torch", "numpy", "transformers", "Pillow", "safetensors")
            },
        )
        yield run.device
        stop = NOW()
        final = machine.sample(idx)
        meta.update(
            initial=first,
            final=final,
            whole_board_j=machine.consumed(first, final),
            device_wall_s=stop - start,
            allocated_peak=torch.cuda.max_memory_allocated(),
            reserved_peak=torch.cuda.max_memory_reserved(),
        )


@contextmanager
def restore(scale, meta):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    with device(meta) as gpu:
        start = NOW()
        root, revision = folder(scale)
        checked = NOW()
        proc = AutoProcessor.from_pretrained(root, local_files_only=True)
        net = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                root,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
            .requires_grad_(False)
            .eval()
            .to(gpu)
        )
        cfg = net.config.text_config
        shape = (cfg.num_hidden_layers, cfg.num_attention_heads)
        tied = (
            net.lm_head.weight.data_ptr()
            == net.model.language_model.embed_tokens.weight.data_ptr()
        )
        if (
            shape != model.HEADS[scale]
            or net.dtype != torch.bfloat16
            or tied != (scale == "2b")
            or cfg.vocab_size != 151936
        ):
            raise ValueError("Unexpected architecture or classifier")
        count = sum(v.numel() for v in net.parameters())
        if any(v.requires_grad or v.device != gpu for v in net.parameters()):
            raise ValueError("Expected a frozen resident backbone")
        print("backbone", scale, count, flush=True)
        meta.update(
            revision=revision,
            parameters=count,
            shape=shape,
            tied=tied,
            verify_s=checked - start,
            load_s=NOW() - checked,
        )
        yield net, proc
