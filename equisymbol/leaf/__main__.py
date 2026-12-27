"""Read a printed question with optional choices. Work in one foreground process."""

import argparse
import json
import os
from pathlib import Path

import torch

from . import MAXIMUM, photo, restore


def take(data, field):
    for form in ("", "_image", "_tokens", "_glyphs"):
        u = getattr(data, field + form, None)
        if u is None:
            continue
        if form == "":
            return u
        if form == "_tokens":
            tokens = json.loads(u)
            if not isinstance(tokens, list):
                raise ValueError("Use an array of native token IDs")
            return tokens
        if not u.is_file() or u.stat().st_size > MAXIMUM:
            raise ValueError("Not a small input file")
        blob = u.read_bytes()
        return photo(blob) if form == "_image" else blob
    return None


def arguments(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("passage", "ask"):
        group = cli.add_mutually_exclusive_group()
        group.add_argument("--" + name, metavar="TEXT")
        group.add_argument("--" + name + "-image", metavar="IMAGE", type=Path)
        group.add_argument("--" + name + "-glyphs", metavar="EQG", type=Path)
        group.add_argument("--" + name + "-tokens", metavar="JSON")
    cli.add_argument("--option", action="append", metavar="TEXT", default=[])
    cli.add_argument("--fixed", action="store_true")
    cli.add_argument(
        "--study", action="store_true", help="Allow unqualified research weights"
    )
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument(
        "--execution",
        choices=("ordinary", "direct", "recheck"),
        default="ordinary",
        help="Optional single-page CUDA execution. Other layouts use ordinary precision.",
    )
    cli.add_argument("--state-dir", type=Path)
    cli.add_argument("--port", type=int, default=8199)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="New output folder")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--check", action="store_true")
    spec = cli.parse_args(args)
    if not spec.out and (
        spec.option
        or spec.fixed
        or any(
            v is not None and k.startswith(("passage", "ask"))
            for k, v in vars(spec).items()
        )
    ):
        cli.error("Use --out with an input")
    if spec.execution != "ordinary" and spec.device != "cuda":
        cli.error("Accelerated paths need --device cuda")
    return spec


def main(args=None):
    spec = arguments(args)
    os.umask(0o077)
    torch.set_num_threads(1)
    if spec.out and spec.out.exists():
        raise SystemExit("Choose a new folder")
    try:
        net = restore(
            spec.device,
            study=spec.study,
            state_dir=spec.state_dir,
            execution=spec.execution,
        )
        if spec.check:
            print(json.dumps(net.stamp, allow_nan=False))
        elif spec.serve:
            from .server import Application

            with Application(net, spec.port) as app:
                print(
                    f"Open http://{app.host}/ from this computer. Ctrl+C to quit.",
                    flush=True,
                )
                try:
                    app.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            src = take(spec, "passage")
            if src is None:
                raise ValueError("Supply a passage or a full photographed page")
            result = net.read(src, take(spec, "ask"), spec.option, fixed=spec.fixed)
            result.save(spec.out)
            print(json.dumps(result.report, allow_nan=False))
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
