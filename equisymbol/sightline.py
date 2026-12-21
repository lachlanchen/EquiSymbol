"""Answer a typed, pictured or edited question locally and return its visible marks."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import torch

from .reading import Segment, file_input
from .visual_dialogue import foveal, reading_field, sightline

# The two-view research selectors require a successful external comparison.
# Until then the ordinary controls are available with no fitted field.
POLICIES = ()
WEIGHTS = None
COUNT = 8_767_123_696


def verify(folder=None):
    from research.reading_field import fetch

    spec = fetch.spec()
    root = Path(folder).expanduser().resolve() if folder else fetch.SOURCE
    for name, info in spec["files"].items():
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing {p}. Use python -m equisymbol.sightline --download or --folder"
            )
        fetch.verify(p, info)
    return root, spec


def build(device, root, spec):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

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
        .to(device)
    )
    config = net.config.text_config
    count = sum(v.numel() for v in net.parameters())
    if (
        count != COUNT
        or (config.num_hidden_layers, config.num_attention_heads)
        != reading_field.HEADS["8b"]
        or config.vocab_size != 151936
        or net.dtype != torch.bfloat16
        or net.lm_head.weight.data_ptr()
        == net.model.language_model.embed_tokens.weight.data_ptr()
    ):
        raise ValueError(
            "Expected the full 8B checkpoint with separate input and output projections"
        )
    theta = None
    if POLICIES:
        table = Path("models/glyph-stream/reading-field/8b.safetensors")
        if sha256(table.read_bytes()).hexdigest() != WEIGHTS:
            raise ValueError("The spatial weights have changed")
        theta = reading_field.parameters(table, "8b", net.device)["field"]
    eye = sightline.printed_question.Eye()
    sizes = dict(
        backbone=count,
        camera=sum(v.numel() for v in eye.model.parameters()),
        location=0 if theta is None else theta.numel(),
    )
    meta = dict(
        model="sightline",
        source=spec["source"],
        revision=spec["revision"],
        components=sizes,
        parameters=sum(sizes.values()),
        device=str(net.device),
        spatial=WEIGHTS,
    )
    return sightline.Reader(net, proc, meta, eye=eye, field=theta, approved=POLICIES)


@contextmanager
def opened(device="0", folder=None):
    """Acquire one local model lease. Never open a second GPU implicitly."""
    if device not in ("0", "1", "cpu"):
        raise ValueError("Use a single device")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    if device == "cpu":
        yield build(device, *verify(folder))
        return
    if torch.cuda.is_initialized():
        raise RuntimeError("Acquire the device before executing GPU operations")
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    from research.stream_runtime import job
    from contextlib import ExitStack

    with ExitStack() as lease:
        try:
            with redirect_stdout(sys.stderr):
                run = lease.enter_context(job(0.94))
        except BlockingIOError as exc:
            raise RuntimeError("The selected GPU already has a model owner") from exc
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        yield build(run.device, *verify(folder))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    administrative = p.add_mutually_exclusive_group()
    administrative.add_argument("--download", action="store_true")
    administrative.add_argument("--check", action="store_true")
    p.add_argument("--folder", help="Existing local Qwen3-VL-8B-Instruct directory")
    p.add_argument("--device", choices=["0", "1", "cpu"], default="0")
    for name in ("--text", "--tokens", "--glyphs", "--image"):
        p.add_argument(name, action=Segment, dest="parts")
    page = p.add_mutually_exclusive_group()
    page.add_argument(
        "--page", help="Photograph, .eqg mark stream or exported page directory"
    )
    page.add_argument("--page-text")
    p.add_argument(
        "--sight", action="store_true", help="Read the request itself as a picture"
    )
    p.add_argument(
        "--document",
        action="store_true",
        help="Short document answer on the measured 64-step setting",
    )
    p.add_argument("--view", choices=(*foveal.UNIFORM, *POLICIES), default="whole")
    p.add_argument("--limit", type=int)
    p.add_argument("--out")
    args = p.parse_args(argv)
    if args.download or args.check:
        if (
            args.parts
            or args.page
            or args.page_text
            or args.out
            or (args.download and args.folder)
        ):
            p.error("Run setup or supply a request separately")
    else:
        if not args.parts or not args.out:
            p.error("Supply a question and a new --out directory")
        if args.document and (
            args.sight
            or not (args.page or args.page_text)
            or args.limit not in (64, None)
        ):
            p.error("--document uses a readable question and a page at 64 decisions")
        if args.view in POLICIES and not args.document:
            p.error("Use --document for a fitted second look")
        if args.limit is not None and not 1 <= args.limit <= 512:
            p.error("Choose 1 to 512 decisions")
        if Path(args.out).exists():
            p.error("Choose a new directory for this reply")
    return args


def main(argv=None):
    args = arguments(argv)
    if args.download:
        from research.reading_field import fetch

        fetch.main()
        return
    if args.check:
        root, info = verify(args.folder)
        print(
            json.dumps(
                dict(source=info["source"], revision=info["revision"], root=str(root))
            )
        )
        return
    start = perf_counter()
    request = [file_input(flag, value) for flag, value in args.parts]
    source = file_input("--page", args.page) if args.page else args.page_text
    with opened(args.device, args.folder) as reader:
        ready = perf_counter()
        reply = reader.read(
            *request,
            page=source,
            document=args.document,
            sight=args.sight,
            mode=args.view,
            limit=args.limit,
        )
        done = perf_counter()
        record = reply.save(args.out)
        print(
            json.dumps(
                dict(
                    text=record["text"],
                    complete=record["complete"],
                    stop=record["stop"],
                    path=record["path"],
                    mode=record["mode"],
                    prepare_s=ready - start,
                    read_s=done - ready,
                    glyphs=str(Path(args.out) / "answer.eqg"),
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
