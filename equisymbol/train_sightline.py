"""Fit one collection with a single visual reader, then use its glyph interface locally.

python -m equisymbol.train_sightline check examples.jsonl
python -m equisymbol.train_sightline fit examples.jsonl new-model
python -m equisymbol.train_sightline read new-model --text "Who signed?" --page a.jpg --photo --sight --out reply
python -m equisymbol.train_sightline serve new-model
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from . import sightline, sightline_model
from .visual_dialogue import lesson_data, lesson_training as train


def log(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p = parser.add_subparsers(dest="mode", required=True)
    check = p.add_parser(
        "check", help="Read the JSONL index locally without loading any weights"
    )
    check.add_argument("collection", type=Path)
    fit = p.add_parser(
        "fit", help="Train on all lines once. Use the same options to resume."
    )
    fit.add_argument("collection", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    fit.add_argument("--folder", help="Local backbone directory")
    fit.add_argument(
        "--resume", action="store_true", help="Continue from a committed optimizer step"
    )
    fit.add_argument(
        "--start",
        default="original",
        help="Use original, ink or a completed model directory",
    )
    fit.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Examples per update, one resident at a time",
    )
    fit.add_argument("--peak", type=float, default=2.5e-5, help="Maximum learning rate")
    fit.add_argument(
        "--score",
        choices=("affinity", "power"),
        default="affinity",
        help="Optional power score for learning from several valid answers",
    )
    fit.add_argument("--seed", type=int, default=train.Settings.seed)
    fit.add_argument("--every", type=int, default=16, help="Save every N steps")
    fit.add_argument(
        "--pause", type=int, help="Save the completed step N and exit before the end"
    )
    for name in ("read", "serve"):
        sub = p.add_parser(
            name, help="Use the completed local model with the usual reader options"
        )
        sub.add_argument("model", type=Path)
        sub.add_argument("options", nargs=argparse.REMAINDER)
    a = parser.parse_args(argv)
    if a.mode not in ("check", "fit"):
        cli = sightline_model.arguments(
            (["--serve"] if a.mode == "serve" else []) + a.options
        )
        if (
            cli.arm != "original"
            or cli.drawings
            or cli.view in sightline_model.APPROVED
            or cli.serve != (a.mode == "serve")
        ):
            parser.error("Use just the named local update and a standard view")
        a.request = cli
    else:
        if a.mode == "fit":
            if a.output.exists() and not a.resume:
                parser.error("Supply a new directory or use --resume")
            if a.resume and not (a.output / "checkpoint.json").is_file():
                parser.error("No checkpoint to resume")
            if a.start not in ("original", "ink"):
                a.start = Path(a.start)
                if not (a.start / "fit.json").is_file():
                    parser.error("Initial update is incomplete")
            if a.start == "ink" and "ink" not in sightline_model.ADAPTATIONS:
                parser.error(
                    "Ink weights unavailable in this release. Use original or a local directory."
                )
    return a


def main(argv=None):
    a = arguments(sys.argv[1:] if argv is None else argv)
    start = perf_counter()
    if a.mode in ("check", "fit"):
        collection = lesson_data.Source(a.collection)
        if a.mode == "check":
            # Verify the packet format as well as each file digest.
            for i in range(len(collection)):
                _ = collection[i]
            log(
                dict(
                    identity=collection.identity,
                    examples=len(collection),
                    verified="index, file bytes and packets",
                    projected=False,
                )
            )
            return
        hp = train.Settings(batch=a.batch, peak=a.peak, seed=a.seed, score=a.score)
        hp.plan(len(collection))
        with sightline.opened(a.device, a.folder) as base:
            ready = perf_counter()
            stats = train.fit(
                base,
                collection,
                a.output,
                start=a.start,
                settings=hp,
                resume=a.resume,
                every=a.every,
                pause=a.pause,
                progress=log,
            )
            log(
                dict(
                    **stats,
                    prepare_s=ready - start,
                    wall_s=perf_counter() - start,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(
                        base.net.device
                    )
                    if base.net.device.type == "cuda"
                    else None,
                )
            )
        return
    cli = a.request
    with sightline.opened(cli.device, cli.folder) as base, train.personalized(
        base, a.model
    ) as reader:
        if cli.serve:
            with sightline_model.browser(reader, cli) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        at = perf_counter()
        reply = sightline_model.invoke(reader, cli)
        end = perf_counter()
        meta = reply.save(cli.out)
        fields = (
            ("index", "option_text", "method")
            if cli.choose
            else ("text", "complete", "stop", "path", "mode")
        )
        log(
            dict(
                **{k: meta[k] for k in fields},
                model=reader.about,
                prepare_s=at - start,
                read_s=end - at,
                glyphs=str(Path(cli.out) / "answer.eqg"),
            )
        )


if __name__ == "__main__":
    main()
