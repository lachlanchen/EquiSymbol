"""Read extractive questions from an original sheet or separate surfaces."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "evidence/stream-v1/ink-span"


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
    cli.add_argument(
        "--study",
        choices=["direct", "predict"],
        help="Explicit experimental weights, irrespective of decision",
    )
    cli.add_argument(
        "--state-dir", type=Path, default=ROOT / ".local/stream-v1/ink-span"
    )
    return cli.parse_args()


def inputs(options):
    from .surface import Surface

    def data(path):
        if not 0 < path.stat().st_size <= 32 << 20:
            raise ValueError("Empty or oversized file")
        return path.read_bytes()

    def take(key):
        def option(suffix):
            return getattr(options, key + suffix)

        if v := option("_image"):
            return Surface.photo(data(v), options.layout)
        if v := option("_glyphs"):
            return Surface.glyphs(data(v))
        if v := option("_tokens"):
            return Surface.tokens(json.loads(data(v)), options.fixed)
        if v := option("_file"):
            return Surface.typed(data(v).decode("utf8"), options.fixed)
        if option(""):
            return Surface.typed(option(""), options.fixed)

    p, q = take("passage"), take("ask")
    if options.form:
        if p or q:
            raise ValueError("Give the complete form alone")
        return Surface.photo(data(options.form), options.layout), None
    if not p or not q:
        raise ValueError(
            "Give both the passage and a question, or an entire printed form"
        )
    return p, q


def restore(directory, device, mode=None):
    from .answer import Model
    from hashlib import sha256

    def receipt(key, digest=None):
        path = BASE / (key + ".json")
        if not path.is_file():
            raise ValueError("Build the local study first. Missing " + key + " record")
        body = path.read_bytes()
        if digest and sha256(body).hexdigest() != digest:
            raise ValueError("Changed release record for " + key)
        return json.loads(body)

    if mode is None:
        closure = receipt("recount")
        result = receipt("result", closure["result"])
        if not (closure["matched"] and result["qualified"]):
            raise ValueError(
                "The compact model did not meet the release conditions. For research select --study explicitly."
            )
        sealed = receipt("closed", result["closed"])
        visual = receipt("vision", sealed["vision"])
        pin = visual["predict"]
        mode = "predict"
    else:
        pin = None
    spec = receipt(mode, pin)
    cache = receipt("course", spec["course"])
    scanner = receipt("scan", cache["scan"])
    eye = ROOT / "models/glyph-stream/ink-span/eye.safetensors"
    net = Model.restore(
        eye,
        scanner["state"],
        directory / (mode + ".safetensors"),
        spec["state"],
        device,
    )
    return net, {
        "mode": mode,
        "visual": scanner["state"],
        "context": spec["state"],
        "coefficients": spec["total"],
        "experimental": pin is None,
    }


def main():
    options = parse()
    start = perf_counter()
    if options.out is not None and options.out.exists():
        raise ValueError("Choose a new output directory")
    os.umask(0o077)
    import torch
    from .surface import files, ask

    torch.set_num_threads(1)
    if options.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.94)
        torch.set_float32_matmul_precision("high")
    net, receipt = restore(options.state_dir, options.device, options.study)
    if options.serve:
        from .desk import serve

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
