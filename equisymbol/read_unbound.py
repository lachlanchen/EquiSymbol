"""Answer with an original glyph interval or withhold the quotation."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from . import unbound_ink as u, read_interval as prior, read_quote as app
from .read_selectively import present, HOME, FIT

SCALE = prior.ROOT / "evidence/stream-v1/unbound-ink/scale.json"


def load(
    pin,
    *,
    device="cpu",
    capture=False,
    folder=prior.CACHE,
    profile=HOME / "visual-calibration/fit.json",
):
    manifest = json.loads(prior.reader.base.verified(SCALE, pin).read_bytes())
    if manifest["bindings"]["profile"] != FIT or set(manifest["limits"]) != set(
        u.COMPONENTS
    ):
        raise ValueError("Mismatched visual groups or decisions")
    rule = u.v.Filter.load(profile, FIT)
    camera = prior.load(
        manifest["bindings"]["fit"], folder=folder, device=device, capture=False
    )
    return u.Reader(camera, rule, manifest["limits"], capture=capture)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    app.argument(p, "", "PAGE")
    app.argument(p, "question-", "QUESTION")
    p.add_argument("--scale-sha256", required=True)
    p.add_argument("--folder", type=Path, default=prior.CACHE)
    p.add_argument("--profile", type=Path, default=HOME / "visual-calibration/fit.json")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True, help="unused output directory")
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    start = perf_counter()
    reader = load(
        args.scale_sha256,
        device=args.device,
        capture=args.device == "cuda",
        profile=args.profile,
        folder=args.folder,
    )
    if args.device == "cuda":
        torch.cuda.synchronize()
    restore = perf_counter() - start
    q, page = app.value(args, "question-"), app.value(args, "")
    start = perf_counter()
    result = reader.read(q, page)
    report, files = present(result)
    report.update(
        seconds=perf_counter() - start,
        restore_s=restore,
        device=args.device,
        calibration=args.scale_sha256,
        parameters=reader.net.inventory()["total"],
    )
    app.save(args.out, report, files)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("status", "text", "interval", "score", "cutoff", "group")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
