"""Run a local reading room and book desk, sharing one model and one open source."""

from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os

import cv2
import torch
from .book_study import Study
from .lightbox import Local

UI = Path(__file__).with_name("study_ui")
EVIDENCE = Path(__file__).resolve().parents[1] / "evidence/stream-v1"


class Desk(Local):
    def __init__(self, workspace, port=0):
        super().__init__(workspace, port, examples=EVIDENCE / "one-model/examples")
        for name, file, mime in (
            ("/study", "index.html", "text/html"),
            ("/study.js", "study.js", "text/javascript"),
            ("/study.css", "study.css", "text/css"),
        ):
            self.files[name] = ((UI / file).read_bytes(), mime + "; charset=utf-8")
        # Both interfaces share the model, server, origin checks and one page.
        original, mime = self.files["/"]
        self.files["/"] = (
            original.replace(
                b'<button id="help"', b'<a href="/study" class="desklink">Book desk</a><button id="help"'
            ),
            mime,
        )
        original, mime = self.files["/style.css"]
        self.files["/style.css"] = (
            original
            + b"\n.desklink{color:#0d5347;text-underline-offset:4px;font-weight:600;white-space:nowrap}",
            mime,
        )


def decision(relative, digest, weights):
    blob = (EVIDENCE / relative).read_bytes()
    if not digest or sha256(blob).hexdigest() != digest:
        raise ValueError("Changed execution decision")
    receipt = json.loads(blob)
    if receipt["bindings"].get("model") != weights:
        raise ValueError("Incompatible model receipt")
    return receipt


def parser():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--kind", choices=["phrase", "evidence", "page"], default="phrase")
    arg.add_argument("--manifest", required=True, type=Path)
    arg.add_argument("--sha256", required=True)
    arg.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    arg.add_argument("--port", type=int, default=8187)
    arg.add_argument("--catalogue", choices=("off", "training", "interactive"), default="off")
    arg.add_argument(
        "--cpu-proof", help="Enable the tested point-value implementation with its signed result"
    )
    arg.add_argument("--long-proof", help="Use the long-field decision with its signed result")
    arg.add_argument("--composition", nargs=2, metavar=("MANIFEST", "SHA256"))
    return arg


def workspace(options):
    if not __debug__:
        raise RuntimeError("Enable the inference checks")
    if options.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if options.cpu_proof:
        proof = decision("visual-phrases/cpu/result.json", options.cpu_proof, options.sha256)
        if not proof["summary"]["passed"]:
            raise ValueError("CPU value elimination not qualified")
    rule = None
    if options.long_proof:
        x = (EVIDENCE / "overlap-reading/result.json").read_bytes()
        if sha256(x).hexdigest() != options.long_proof:
            raise ValueError("Changed long-field trial")
        result = json.loads(x)
        decision("overlap-reading/freeze.json", result["bindings"]["freeze"], options.sha256)
        rule = result["decision"]["use"]
        if rule not in ("raw", "overlap"):
            raise ValueError("No long method qualified")
    return Study.load(
        options.kind,
        options.manifest,
        options.sha256,
        device=options.device,
        catalogue=False if options.catalogue == "off" else options.catalogue,
        bundle=options.composition,
        point=bool(options.cpu_proof),
        long_rule=rule,
    )


def main(argv=None):
    options = parser().parse_args(argv)
    model = workspace(options)
    try:
        with Desk(model, options.port) as server:
            print(json.dumps(model.info), flush=True)
            print(server.url + "/study", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        model.close()


if __name__ == "__main__":
    main()
