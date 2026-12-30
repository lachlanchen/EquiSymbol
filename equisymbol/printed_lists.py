"""Return an ordered list of quotations with the local visual reader on one GPU.

The first decision targets recovery of individual parts. The second uses
the most probable complete list. Inspect the original prints before citing.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def load():
    """Match the deployed set reader and its inference precision."""
    import torch
    from equisymbol.list_page import ROOT, WEIGHTS
    from equisymbol.set_reader import Reader

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one NVIDIA GPU using CUDA_VISIBLE_DEVICES")
    torch.cuda.set_per_process_memory_fraction(0.94, 0)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    return Reader.restore(
        ROOT / ".local/stream-v1/answer-sets/pooled.safetensors",
        expected=WEIGHTS["model"],
        joint=WEIGHTS["joint"],
        camera=WEIGHTS["camera"],
        device="cuda",
        graphs=True,
    )


def options(argv):
    p = argparse.ArgumentParser(
        prog="ilm-quotes", description=__doc__, allow_abbrev=False
    )
    left = p.add_mutually_exclusive_group(required=True)
    left.add_argument(
        "--page", type=Path, help="Picture, text file, .eqg, .eqp or token list in JSON"
    )
    left.add_argument("--passage", help="Passage as text")
    right = p.add_mutually_exclusive_group(required=True)
    right.add_argument("--ask", help="Question as text")
    right.add_argument(
        "--read", type=Path, help="Question file in any supported page format"
    )
    p.add_argument(
        "--out", type=Path, help="New folder for the offline report and glyph streams"
    )
    return p, p.parse_args(argv)


def main(argv=None):
    p, a = options(argv)
    from equisymbol import list_page as app
    from equisymbol import page_packets as io

    try:
        out = a.out.absolute() if a.out is not None else None
        if out is not None and (out.exists() or out.is_symlink()):
            raise FileExistsError("Choose a new output directory")
        page = io.blob(a.page) if a.page is not None else a.passage
        question = io.blob(a.read) if a.read is not None else a.ask
        old = Path.cwd()
        try:
            os.chdir(app.ROOT)
            result = app.read(load(), page, question)
        finally:
            os.chdir(old)
        if out is not None:
            result.save(out)
        print(
            json.dumps(
                {k: result.summary(k) for k in app.RULES},
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        p.exit(2, f"Cannot read this list. {exc}\n")


if __name__ == "__main__":
    os.umask(0o077)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
