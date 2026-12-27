"""Read Chinese print locally. Write a new reply, quote the passage or return a visible option."""

import argparse
import json
import os
from pathlib import Path
import torch
from equisymbol.leaf.__main__ import take
from . import live


def arguments(args):
    app = argparse.ArgumentParser(description=__doc__)
    for key in ("passage", "ask"):
        g = app.add_mutually_exclusive_group()
        g.add_argument("--" + key)
        g.add_argument("--" + key + "-tokens", metavar="JSON")
        g.add_argument("--" + key + "-image", metavar="IMAGE", type=Path)
        g.add_argument("--" + key + "-glyphs", metavar="EQG", type=Path)
    modes = app.add_mutually_exclusive_group()
    modes.add_argument("--option", action="append", default=[])
    modes.add_argument("--quote", action="store_true")
    action = app.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--serve", action="store_true")
    action.add_argument("--out", type=Path)
    app.add_argument("--arm", choices=("jump", "follow", "fold"), default="follow")
    app.add_argument("--state-dir", type=Path)
    app.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    app.add_argument("--port", type=int, default=8201)
    data = app.parse_args(args)
    if not data.out and (
        data.option
        or data.quote
        or any(
            k.startswith(("passage", "ask")) and v is not None
            for k, v in vars(data).items()
        )
    ):
        app.error("Use --out with an input")
    if data.out and data.out.exists():
        app.error("Use a new output directory")
    if data.out and not any(
        k.startswith("passage") and v is not None for k, v in vars(data).items()
    ):
        app.error("Supply a source field")
    return data


def main(args=None):
    os.umask(0o077)
    spec = arguments(args)
    torch.set_num_threads(1)
    try:
        reader = live.restore(spec.device, arm=spec.arm, state_dir=spec.state_dir)
        if spec.serve:
            from .server import Application

            with Application(reader, spec.port) as app:
                print(
                    f"Local research reader at http://{app.host}/  Ctrl+C to quit.",
                    flush=True,
                )
                try:
                    app.serve_forever()
                except KeyboardInterrupt:
                    pass
        elif spec.check:
            print(json.dumps(reader.stamp, allow_nan=False))
        else:
            res = reader.read(
                take(spec, "passage"),
                take(spec, "ask"),
                spec.option,
                compose=not (spec.quote or spec.option),
            )
            res.save(spec.out)
            print(json.dumps(res.report, allow_nan=False))
    except (OSError, ValueError, ArithmeticError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
