"""Answer a question with the original glyph interval and a separate proposed spelling."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from . import read_quote as app, interval_reader as reader

ROOT = Path(__file__).resolve().parents[1]
STOCK = ROOT / ".local/stream-v1/visual-phrases/embedding.npy"
FIT = ROOT / "evidence/stream-v1/interval-fibres/fit.json"
CACHE = Path.home() / ".cache/equisymbol/interval-fibres"


def load(pin, *, mode="conserve", folder=CACHE, device="cpu", capture=False):
    if torch.device(device).type == "cuda":
        reader.strict.prepare()
    if mode not in reader.LAWS:
        raise ValueError("Choose one of the registered reading laws")
    manifest = json.loads(reader.base.verified(FIT, pin).read_bytes())
    if manifest.get("stage") != "fit" or not manifest["complete"] or manifest["reset"]:
        raise ValueError("Need terminal fit")
    when, law = reader.LAWS[mode]
    head = (
        None
        if when is None
        else (Path(folder) / (when + ".safetensors"), manifest["files"][when]["sha256"])
    )
    return reader.load(
        (app.s.DEEP, app.s.READER), head, STOCK, law=law, device=device, capture=capture
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    app.argument(p, "", "PAGE")
    app.argument(p, "question-", "QUESTION")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--fit-sha256", required=True)
    p.add_argument("--folder", type=Path, default=CACHE)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--law", choices=list(reader.LAWS), default="conserve")
    a = p.parse_args(argv)
    if a.out.exists():
        raise FileExistsError("Choose an unused reply directory")
    torch.set_num_threads(1)
    t = perf_counter()
    model = load(
        a.fit_sha256,
        mode=a.law,
        folder=a.folder,
        device=a.device,
        capture=a.device == "cuda",
    )
    if a.device == "cuda":
        torch.cuda.synchronize()
    setup = perf_counter() - t
    query, page = app.value(a, "question-"), app.value(a, "")
    t = perf_counter()
    result, assets = app.read(model, query, page)
    if a.law == "prior":
        result["mass"] = None
    result.update(
        seconds=perf_counter() - t,
        restore_s=setup,
        law=a.law,
        fit=a.fit_sha256,
        parameters=model.inventory()["total"],
        device=a.device,
    )
    app.save(a.out, result, assets)
    print(
        json.dumps(
            {k: result[k] for k in ("text", "interval", "status", "law")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
