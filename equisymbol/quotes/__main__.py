"""Quote Chinese print from a passage or refuse an unsupported request."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from . import restore, WEIGHTS
from equisymbol.ink_span.__main__ import inputs


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--form", type=Path, help="An entire labelled page, including its question"
    )
    for kind in ("passage", "ask"):
        fields = cli.add_mutually_exclusive_group()
        fields.add_argument("--" + kind, metavar="TEXT")
        fields.add_argument("--" + kind + "-file", type=Path, help="UTF-8 text file")
        fields.add_argument("--" + kind + "-image", type=Path, help="JPEG, WebP or PNG")
        fields.add_argument(
            "--" + kind + "-glyphs", type=Path, help="EQG with the original marks"
        )
        fields.add_argument(
            "--" + kind + "-tokens", type=Path, help="JSON array of native content IDs"
        )
    cli.add_argument(
        "--layout",
        choices=["auto", "form", "camera"],
        default="auto",
        help="Infer line geometry, use 32px rows or find ink baselines",
    )
    cli.add_argument(
        "--fixed", action="store_true", help="Typeset text and tokens on a square grid"
    )
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New directory")
    action.add_argument(
        "--serve", action="store_true", help="Local photo and question desk"
    )
    cli.add_argument("--port", type=int, default=8199)
    cli.add_argument("--reader", choices=["whole", "empty"], required=True)
    cli.add_argument(
        "--study",
        action="store_true",
        help="Allow a reader which missed the registered criteria",
    )
    cli.add_argument("--state-dir", type=Path, default=WEIGHTS)
    return cli.parse_args()


def main():
    options = parse()
    start = perf_counter()
    if options.out is not None and options.out.exists():
        raise ValueError("Choose a new output directory")
    os.umask(0o077)
    import torch
    from equisymbol.ink_span.surface import files, ask

    torch.set_num_threads(1)
    if options.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.94)
        torch.set_float32_matmul_precision("high")
    net, receipt = restore(
        options.reader, options.device, study=options.study, state_dir=options.state_dir
    )
    if options.serve:
        from .web import serve

        return serve(net, receipt, options.port)
    loaded = perf_counter()
    src, q = inputs(options)
    result = ask(net, src, q)
    exports = files(src, q, result, receipt)
    options.out.mkdir(parents=True)
    for name, blob in exports.items():
        (options.out / name).write_bytes(blob)
    print(
        json.dumps(
            dict(
                status=result.status,
                span=result.span,
                model=receipt,
                restore=loaded - start,
                reply=perf_counter() - loaded,
                files=sorted(exports),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
