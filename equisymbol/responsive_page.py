"""Let a single visual model quote, calculate or decline without an input switch."""

from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
import json
import math
import torch

from . import addressed_reader as law
from . import paragraph_reader as visual
from . import number_places as g
from . import turn_reader
from . import mark_sheet
from .direct_reader import location, digest
from .bilingual_reader import PARTS


def assets(path, pin):
    if not pin or digest(Path(path)) != pin:
        raise ValueError("Check the combined reader manifest")
    data = json.loads(Path(path).read_bytes())
    if data["format"] != "EquiSymbol/Response/1" or set(data["parts"]) != PARTS:
        raise ValueError("Expected the response model")
    paths = {k: location(name) for k, name in data["parts"].items()}
    if (
        len(set(paths.values())) != 6
        or data["policy"] not in ("page", "address")
        or len(data["cuts"]) != 2
        or not all(math.isfinite(c) for c in data["cuts"])
    ):
        raise ValueError("Invalid weights or controls")
    for k, p in paths.items():
        expected = data["files"][data["parts"][k]]
        if digest(p) != expected["sha256"] or p.stat().st_size != expected["bytes"]:
            raise ValueError("Incorrect weights for " + k)
    return data, paths


def assemble(path, pin):
    """Six addressed artifacts. No predecessor network is restored."""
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

    data, p = assets(path, pin)

    def weight(k):
        return data["files"][data["parts"][k]]["sha256"]

    if (
        p["glyph"].resolve() != location(CAMERA.as_posix()).resolve()
        or weight("glyph") != CAMERA_SHA
    ):
        raise ValueError("Unexpected printed-mark camera")
    device = torch.device("cpu")
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        groups = json.loads(p["phrases"].read_bytes())
        dictionary = Lexicon(groups["keys"], groups["scores"])
        net = law.Reader(
            EvidenceReader(len(dictionary.scores), depth=12),
            addressed=data["policy"] == "address",
        )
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
            visual_cache.references(), p["table"].read_bytes(), weight("table")
        )
        view = SimpleNamespace(
            device=device, layer=SimpleNamespace(encoder=SimpleNamespace(optical=front))
        )
        eye = visual_features.FeatureReader(
            load_part(visual_features.Camera(), load_file(str(p["line"]))),
            cache.space(view),
            weight("line"),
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
        field.attention = SimpleNamespace(lexicon=dictionary)
        field.reader = None
        return t.Reader(field, "joint"), net, tuple(data["cuts"])


@dataclass(frozen=True)
class Decision:
    best: g.Choice
    script: int
    cutoff: float
    log_odds: float
    evidence: float
    probability: float
    empty: float

    @property
    def declined(self):
        return self.log_odds < self.cutoff

    def as_dict(self):
        return {
            k: getattr(self, k)
            for k in (
                "script",
                "cutoff",
                "log_odds",
                "evidence",
                "probability",
                "empty",
                "declined",
            )
        }


def decide(prediction, values, score, script, cuts):
    best = prediction.choose(values)
    if not (0 < best.mass <= 1.00001 and math.isfinite(score)):
        raise ArithmeticError("Non-finite posterior")
    yes = math.exp(-math.log1p(math.exp(-abs(score))) + min(score, 0.0))
    no = math.exp(-math.log1p(math.exp(-abs(score))) + min(-score, 0.0))
    return Decision(
        best,
        int(script),
        float(cuts[script]),
        score + math.log(best.mass),
        score,
        yes * best.mass,
        no,
    )


def forecasts(output, scene):
    priors = visual.forecasts(output.positive, scene)
    odds = output.log_odds.tolist()
    scripts = output.script.argmax(1).tolist()
    if not torch.isfinite(output.script).all():
        raise ArithmeticError("Invalid script estimate")
    return zip(priors, odds, scripts, strict=True)


@dataclass(frozen=True)
class Reply:
    decision: Decision
    answer: visual.Answer | None
    conditional: visual.Distribution


def interpret(raw, places, view, pen, cuts):
    prediction, score, script = raw
    q = len(view.question)
    law = visual.distribution(q, len(view.keys) - q, prediction)
    gate = decide(law, [p.value for p in places], score, script, cuts)
    result = None if gate.declined else visual.answer(view, places, law, pen)
    if result is not None and result.decision != gate.best:
        raise ArithmeticError("Different action after decoding")
    return Reply(gate, result, law)


class Reader:
    """CPU optics shared by all input types. The page state belongs to the caller."""

    @classmethod
    @torch.inference_mode()
    def load(cls, index, *, pin, device="cpu"):
        camera, net, cuts = assemble(index, pin)
        return cls(camera, net.to(device), cuts)

    @torch.inference_mode()
    def __init__(self, eye, model, cuts):
        self.lock = eye.lock
        self.gap = eye.gap
        self.system = mark_sheet._View(eye.system)
        self.dictionary = eye.system.attention.lexicon
        self.grammar = g.Projection(
            list(
                map(
                    eye.system._key,
                    eye.system.model.prepare(g.KNOWN).working.visual.cells,
                )
            )
        )
        self.pen = visual.Pen(visual.lexicon().alphabet)
        self.model = model
        if model.training or any(w.requires_grad for w in model.parameters()):
            raise ValueError("Use terminal inference weights")
        self.device = next(model.parameters()).device
        self.cuts = cuts

    @torch.inference_mode()
    def open(self, paper):
        with self.lock:
            page = turn_reader.Page(self.system, visual.content(paper))
            if page.photo:
                _, _, _, gaps, states = page.data
                page.system = mark_sheet._View(
                    self.system._camera, mark_sheet._Field(states, gaps)
                )
            return page

    @torch.inference_mode()
    def question(self, input):
        with self.lock:
            raw = visual.content(input)
            cap = None
            if turn_reader.photograph(raw):
                photo = turn_reader.Page(self.system, raw)
                if photo.n > 256:
                    raise ValueError("Too many question marks")
                cap = photo.observe(self.gap).original
                q = cap.stream(0, photo.n, proposed=True)
            else:
                q = self.system.model.prepare(raw).working.visual.strip_labels()
            if not 1 <= len(q) <= 256:
                raise ValueError("Expected a question between 1 and 256 marks")
            return q, cap

    @torch.inference_mode()
    def fields(self, view):
        n = len(view.question)
        sites = list(g.scan(self.grammar(view.keys[n:])))[: g.MAXIMUM]
        return sites, visual.tensors(view, self.dictionary, sites, self.device)

    @torch.inference_mode()
    def inspect(self, view, plan=None):
        with self.lock:
            places, args = plan if plan is not None else self.fields(view)
            result = self.model(*args)
            (raw,) = forecasts(result, args[-1])
            return interpret(raw, places, view, self.pen, self.cuts)

    @torch.inference_mode()
    def read(self, page, question):
        with self.lock:
            q, cap = self.question(question)
            if isinstance(page, turn_reader.Page):
                if page.system._camera is not self.system._camera:
                    raise ValueError("Page belongs to a different reader")
            else:
                page = self.open(page)
            view = page.observe(q)
            return self.inspect(view), view, cap

    def ask(self, page, question):
        return self.read(page, question)[0]
