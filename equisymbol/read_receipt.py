"""Read five receipt fields, preserving the chosen crop and the predicted ink."""

from pathlib import Path
from contextlib import redirect_stdout
import argparse
import json
import sys
import cv2
import torch

from .read_amounts import export
from .visual_dialogue import transfer_amounts as reader, runtime, exchange


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=tuple(reader.CONDITIONS), default="outside")
    p.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Choose an unused output directory")
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False)
    page = reader.photo(exchange.read("image", args.receipt))
    with redirect_stdout(sys.stderr), runtime.machine(args.device) as device:
        model = reader.Reader.load(device=device, mode=args.mode)
        results = model.page(page)
        export(page, results, model, args.out)
    print(json.dumps(results.fields, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
