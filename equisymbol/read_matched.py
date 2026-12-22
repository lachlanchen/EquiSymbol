"""Answer with an original glyph interval or withhold the quotation."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from . import matched_quotation as u, read_interval as prior, read_quote as app
from .read_selectively import present, HOME, FIT

SCALE = prior.ROOT / "evidence/stream-v1/parallel-vacancy/fit.json"


def load(
    pin,
    *,
    device="cpu",
    capture=False,
    folder=prior.CACHE,
    profile=HOME / "visual-calibration/fit.json",
    weights=HOME / "parallel-vacancy/weights",
):
    manifest = json.loads(prior.reader.base.verified(SCALE, pin).read_bytes())
    bound = manifest["bindings"]
    if bound["old"]["profile"] != FIT:
        raise ValueError("Calibration identity mismatch")
    previous = prior.ROOT / "evidence/stream-v1/unbound-ink/scale.json"
    earlier = json.loads(
        prior.reader.base.verified(previous, bound["previous"]).read_bytes()
    )
    if bound["old"] != earlier["bindings"]:
        raise ValueError("Different visual backbone")
    rule = u.v.Filter.load(profile, FIT)
    camera = prior.load(
        bound["old"]["fit"], folder=folder, device=device, capture=False
    )
    heads = u.restore_heads(manifest, weights, device, False)
    return u.Reader(
        camera,
        rule,
        heads,
        manifest["limits"] | {"transport": earlier["limits"]["transport"]},
        capture=capture,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    app.argument(p, "", "PAGE")
    app.argument(p, "question-", "QUESTION")
    p.add_argument("--fit-sha256", required=True)
    p.add_argument("--weights", type=Path, default=HOME / "parallel-vacancy/weights")
    p.add_argument("--folder", type=Path, default=prior.CACHE)
    p.add_argument("--profile", type=Path, default=HOME / "visual-calibration/fit.json")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True, help="unused output directory")
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    u.strict.prepare()
    start = perf_counter()
    reader = load(
        args.fit_sha256,
        device=args.device,
        capture=args.device == "cuda",
        profile=args.profile,
        folder=args.folder,
        weights=args.weights,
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
        fit=args.fit_sha256,
        parameters=reader.size()["total"],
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
