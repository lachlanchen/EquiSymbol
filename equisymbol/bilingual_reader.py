"""Quote or decline with the trained bilingual window reader and Region eye.

Text and ID inputs enter through the same optical table as existing ink.
For a pair of photos the two fields are read independently. No names or
question text are provided to the model in the photographic path.
"""

from __future__ import annotations

import json
from pathlib import Path
import math
import threading
from types import SimpleNamespace

from .direct_reader import location, digest, ROOT

PIN = "bf4901ab00b27364f54a112c7244a4b567609bb2f93b35ce73bb01b3f3366a6b"
INDEX = ROOT / "evidence/stream-v1/bilingual-desk/reader.json"
PARTS = {"phrases", "projection", "state", "table", "glyph", "line"}


def assets(path=INDEX):
    path = Path(path)
    if digest(path) != PIN:
        raise ValueError("Incorrect bilingual reader manifest")
    data = json.loads(path.read_bytes())
    if data["format"] != "EquiSymbol/Bilingual/1" or set(data["parts"]) != PARTS:
        raise ValueError("Expected the bilingual passage reader")
    paths = {key: location(name) for key, name in data["parts"].items()}
    if len(set(paths.values())) != 6 or not all(math.isfinite(x) for x in data["cuts"]):
        raise ValueError("Invalid weights or controls")
    for k, f in paths.items():
        pin = data["files"][data["parts"][k]]
        if digest(f) != pin["sha256"] or f.stat().st_size != pin["bytes"]:
            raise ValueError("Incorrect weights for " + k)
    return data, paths


def assemble(path=INDEX):
    """Six addressed artifacts. No predecessor network is restored."""
    import torch
    from torch import nn
    from safetensors.torch import load_file
    from radial.stream_unlabelled_reader import camera, CAMERA, CAMERA_SHA
    from . import turn_reader as t, visual_cache, visual_features
    from .evidence_reader import EvidenceReader
    from .page_reflow import Continuous
    from .phrase_runs import Lexicon
    from .phrase_system import load_part
    from .pipeline import Pipeline
    from .vision import VisualInput

    data, p = assets(path)

    def pin(k):
        return data["files"][data["parts"][k]]["sha256"]

    if (
        p["glyph"].resolve() != location(CAMERA.as_posix()).resolve()
        or pin("glyph") != CAMERA_SHA
    ):
        raise ValueError("Unexpected printed-mark camera")
    device = torch.device("cpu")
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        groups = json.loads(p["phrases"].read_bytes())
        dictionary = Lexicon(groups["keys"], groups["scores"])
        net = t.ws.m.Reader(EvidenceReader(len(dictionary.scores), depth=12))
        load_part(net, load_file(str(p["state"])))
        if sum(v.numel() for v in net.parameters()) != data["trainable"]:
            raise ValueError("Wrong window model")
        front = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
        )
        load_part(front, load_file(str(p["projection"])), "encoder.optical.")
        cache = visual_cache.Table.restore(
            visual_cache.references(), p["table"].read_bytes(), pin("table")
        )
        view = SimpleNamespace(
            device=device, layer=SimpleNamespace(encoder=SimpleNamespace(optical=front))
        )
        eye = visual_features.FeatureReader(
            load_part(visual_features.Camera(), load_file(str(p["line"]))),
            cache.space(view),
            pin("line"),
        )
        vision = VisualInput(device=device, reader=eye, match=False)
        source = Pipeline(
            layer=vision,
            writer=SimpleNamespace(
                writer=SimpleNamespace(camera=camera(device=device))
            ),
            correction=None,
            device=device,
        )
        field = Continuous(
            net.base,
            layer=source,
            cache=cache,
            projection=front,
            lexicon=dictionary,
            hashes=groups["hashes"],
            capture=False,
        )
        field.restore_spaces = True
        field.extra = ()
        field.attention = t.ws.Run(net, dictionary, False)
        return t.Reader(field, "joint"), tuple(data["cuts"])


class Reader:
    def __init__(self, engine, cuts, *, summarize):
        from . import turn_reader as t

        if summarize:
            from .mark_sheet import _View

            self.system = _View(engine.system)
        else:
            self.system = engine.system
        self.gap = engine.gap
        self.cuts = cuts
        self.engine = t.ws.Reader(self.system, "joint", cuts, PIN)
        self.lock = threading.RLock()

    @classmethod
    def load(cls, *, summarize=False):
        engine, cuts = assemble()
        return cls(engine, cuts, summarize=summarize)

    def read(self, paper, question):
        from . import turn_reader as t
        import torch

        with self.lock, torch.inference_mode():
            capture = None
            if t.photograph(question):
                card = t.Page(self.system, question)
                if card.n > t.ws.m.QUESTION:
                    raise ValueError("The question exceeds 256 marks")
                capture = card.observe(self.gap).original
                query = capture.stream(0, card.n, proposed=True)
            else:
                query = self.system.model.prepare(
                    question
                ).working.visual.strip_labels()
            if not 1 <= len(query) <= t.ws.m.QUESTION:
                raise ValueError("Question outside the supported mark range")
            view = t.Page(self.system, paper).observe(query)
            return self.engine.select(view), view, capture
