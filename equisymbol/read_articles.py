"""Run the Book desk with full article reading for longer streams.

The first 960 marks, including a question, fit in one reading. Longer sources
use learned window scores and return a single original region. Every call
observes the current stream after edits. The writer and library are unchanged.
"""

from __future__ import annotations
import json
import os
from hashlib import sha256
from time import perf_counter

import cv2
import numpy as np
import torch

from . import study, article_scale
from .book_study import Study, Display, room
from .overlap_law import LIMIT

ROOT = study.EVIDENCE / "article-scale"
TEST = "81e65e09cc972beddbd6f3dcda05cc611bd24722239b06a37f10cd5b6513091e"
READER = "93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc"


def coefficients(fingerprint, root=ROOT, decision=TEST):
    """Require the scoring, reconstruction and weight receipts for this model."""

    def load(name, expected):
        b = (root / name).read_bytes()
        if not expected or sha256(b).hexdigest() != expected:
            raise ValueError("Changed full-page resource " + name)
        return b

    if decision != TEST or fingerprint != READER:
        raise ValueError("Use the evaluated six-layer reader and its full-page result")
    result = json.loads(load("result.json", decision))
    choice = result["decision"]
    if not choice["use"] or not all(choice["criteria"].values()):
        raise ValueError("Full-page reading did not qualify")
    b = result["bindings"]
    replay = json.loads(load("replay.json", b["audit"]))
    seal = json.loads(load("freeze.json", b["freeze"]))["bindings"]
    fit = json.loads(load("fit.json", seal["fit"]))
    if (
        seal["model"] != fingerprint
        or fit["bindings"]["model"] != fingerprint
        or replay["bindings"]["freeze"] != b["freeze"]
        or seal["weights"] != fit["weights"]
        or not fit["admitted"]
    ):
        raise ValueError("Incompatible article reader")
    vector = np.frombuffer(load("scale.f64", fit["weights"]), "<f8")
    if vector.shape != (article_scale.WIDTH,) or not np.isfinite(vector).all():
        raise ValueError("Invalid scale coefficients")
    return vector


class ArticleStudy(Study):
    def attach_scale(self, vector):
        if self.info["kind"] != "phrase" or self.info["digest"] != READER or self.long_rule is not None:
            raise ValueError("A signed, unextended Bound reader is required")
        self.vector = vector
        self.info["additions"]["article"] = len(vector)
        self.info["parameters"] += len(vector)
        self.info.update(
            long_rule="learned", long_proof=TEST, article_bytes=vector.nbytes, article_question_limit=256
        )

    def _respond(self, req, t):
        if req["op"] != "find":
            return super()._respond(req, t)
        room.check(req, "question")
        q = self._ink(req["question"])
        active = self.state.page
        if not 0 < len(q) <= LIMIT:
            raise ValueError("Use a question of one to 960 signs")
        if len(q) + len(active) > LIMIT and len(q) > 256:
            raise ValueError("For longer pages, shorten the question to 256 marks or fewer.")
        out = article_scale.ask(active, q, self.vector)
        elapsed = perf_counter() - t
        view = Display(self.joint)
        if out["status"] == "ok":
            view.add("evidence", out["original"])
            view.add("answer", out["visual"])
        view.add("question", q)
        public = (
            "status",
            "stop",
            "start",
            "end",
            "locations",
            "probability",
            "word",
            "method",
            "windows",
            "probabilities",
        )
        return view.seal(
            seconds=elapsed, revision=self.state.revision, **{k: out[k] for k in public if k in out}
        )


def workspace(args):
    if not __debug__ or args.kind != "phrase" or args.long_proof:
        raise ValueError("Enable checks and supply the unextended phrase model")
    vector = coefficients(args.sha256)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.cpu_proof:
        record = study.decision("visual-phrases/cpu/result.json", args.cpu_proof, args.sha256)
        if not record["summary"]["passed"]:
            raise ValueError("CPU computation did not qualify")
    app = ArticleStudy.load(
        "phrase",
        args.manifest,
        args.sha256,
        device=args.device,
        catalogue=False if args.catalogue == "off" else args.catalogue,
        bundle=args.composition,
        point=bool(args.cpu_proof),
    )
    try:
        app.attach_scale(vector)
    except BaseException:
        app.close()
        raise
    return app


def main(argv=None):
    parser = study.parser()
    parser.description = __doc__
    args = parser.parse_args(argv)
    app = workspace(args)
    try:
        with study.Desk(app, args.port) as server:
            print(json.dumps(app.info), flush=True)
            print(server.url + "/study", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
