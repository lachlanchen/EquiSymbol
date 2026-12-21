"""Read a page and either return the answer's original glyphs or decline to quote it."""

from __future__ import annotations
from pathlib import Path
import argparse
import json
from time import perf_counter

import torch
from .visual_quotation import Reader
from . import read_quote as app

HOME = Path.home() / ".cache/equisymbol"
FIT = "d729f76e2e95bad3eaee0b0d30fc7d86e6310aa47f13726b029d86903d7a5ca0"


def present(result):
    v = result.verdict
    data, files = app.prepare(v.proposal, v)
    data.update(
        group=result.group,
        score_components=result.scores,
        direction="release at the threshold or above",
    )
    return data, files


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    app.argument(p, "", "PAGE")
    app.argument(p, "question-", "QUESTION")
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="unused directory for glyphs and decision",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--filter", type=Path, default=HOME / "visual-calibration/fit.json")
    p.add_argument(
        "--reader", type=Path, default=HOME / "quote-or-silence/models/calibration.json"
    )
    p.add_argument(
        "--compact-sums",
        action="store_true",
        help="omit the unused vector mean in CUDA",
    )
    a = p.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.set_num_threads(1)
    t = perf_counter()
    model = Reader.load(
        a.filter,
        FIT,
        a.reader,
        device=a.device,
        capture=a.device == "cuda",
        stream=a.compact_sums,
    )
    rest = perf_counter() - t
    t = perf_counter()
    data, files = present(model.read(app.value(a, "question-"), app.value(a, "")))
    data.update(
        seconds=perf_counter() - t,
        restore_s=rest,
        device=a.device,
        compact_sums=model.compact,
        fit=FIT,
    )
    app.save(a.out, data, files)
    print(
        json.dumps(
            {
                k: data[k]
                for k in ("status", "text", "interval", "score", "cutoff", "group")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
