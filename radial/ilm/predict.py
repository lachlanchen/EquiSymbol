"""Predict the effect of the pictured question at covered glyph addresses.

Use repeated --at switches with zero-based positions or start:stop intervals
(exclusive stop). The default masks the specified ink before measuring it.
--reveal adds a separate diagnostic reading AFTER completing both predictions.
Inputs may be repeated to mix text, tokens and photographs in order.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from hashlib import sha256
import numpy as np
from .records import Media
from .paper import BookInput
from .forecast import PredictiveReader
from ..glyph_input import Part


def parse_sites(values, n):
    sites = []
    for item in values:
        pos = item.split(":")
        if len(pos) == 1:
            a = int(item)
            b = a + 1
        elif len(pos) == 2:
            a, b = map(int, pos)
        else:
            raise ValueError("Specify INDEX or START:STOP")
        if not 0 <= a < b <= n or len(sites) + b - a > n:
            raise ValueError(f"Use distinct zero-based positions within {n} source cells")
        sites.extend(range(a, b))
    if not sites or len(sites) != len(set(sites)):
        raise ValueError("Use disjoint, nonempty site lists")
    return sites


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    for key in ("question", "source"):
        for suffix in (
            "",
            "-tokens",
            "-bytes",
            "-qwen",
            "-image",
            "-glyph",
            "-frame",
            "-file",
            "-stream",
        ):
            p.add_argument(
                "--" + key + suffix, action=Part, dest=key, metavar="PATH" if suffix else "TEXT"
            )
    p.add_argument("--at", action="append", required=True)
    checkpoint = p.add_mutually_exclusive_group()
    checkpoint.add_argument("--model", choices=("effect", "detached"))
    checkpoint.add_argument("--weights", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--reveal", action="store_true")
    p.add_argument("--press", choices=("shape", "trained"), default="trained")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    return p


def execute(opts):
    started = perf_counter()
    import torch

    torch.set_num_threads(1)
    if bool(opts.sha256) != bool(opts.weights):
        raise ValueError("Supply both the model file and its external SHA-256")
    dest = opts.output
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new output directory")
    layer = BookInput(press=opts.press)
    kw = dict(device=opts.device, layer=layer)
    net = (
        PredictiveReader(opts.weights, opts.sha256, **kw)
        if opts.weights
        else PredictiveReader.bundled(opts.model or "effect", **kw)
    )
    media = Media(net.input)
    q = media.command(opts.question)
    p = media.command(opts.source)
    at = parse_sites(opts.at, len(p))
    ready = perf_counter()
    out = net.inspect(q, p, at, reveal=opts.reveal)
    arrays = dict(predicted=out.prediction.values, erased=out.erased.values, difference=out.difference)
    if opts.reveal:
        arrays.update(revealed=out.reference.values, cosine=out.comparison())
    arrays = {k: v.detach().float().cpu().numpy() for k, v in arrays.items()}
    checks = {k: sha256(v.astype("<f4").tobytes()).hexdigest() for k, v in arrays.items()}
    magnitude = np.linalg.norm(arrays["difference"], axis=1)
    report = dict(
        schema=1,
        model=net.pin,
        press=opts.press,
        question=q.fingerprint,
        source=p.fingerprint,
        source_length=len(p),
        question_length=len(q),
        positions=at,
        visits=out.coverage,
        windows=out.windows,
        channels=arrays["predicted"].shape[1],
        change_norm=magnitude.tolist(),
        little_endian_float32=checks,
        revealed=bool(opts.reveal),
        seconds=dict(prepare=ready - started, restore_and_measure=perf_counter() - ready),
    )
    if opts.reveal:
        report.update(cosine=arrays["cosine"].tolist())
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        root = Path(temporary)
        np.savez(root / "fields.npz", positions=np.asarray(at, dtype="<i8"), **arrays)
        (root / "inspection.json").write_text(encoded + "\n", encoding="utf8")
        root.rename(dest)
    return report


def main():
    p = parser()
    args = p.parse_args()
    try:
        report = execute(args)
    except (ValueError, OSError, RuntimeError) as e:
        p.error(str(e))
    print(
        json.dumps(
            dict(
                file=str(args.output / "inspection.json"),
                positions=len(report["positions"]),
                source_length=report["source_length"],
                channels=report["channels"],
                revealed=report["revealed"],
            )
        )
    )


if __name__ == "__main__":
    main()
