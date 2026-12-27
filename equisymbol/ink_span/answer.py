"""Original source rectangles, executable addresses and a reversible EQG answer."""

from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import torch
from torch import nn
from safetensors.torch import load_file
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.reading_edition import printed
from . import camera, eye, context


def load(path, pin):
    if not pin or sha256(Path(path).read_bytes()).hexdigest() != pin:
        raise ValueError("Incorrect weight digest")
    return load_file(path, device="cpu")


@dataclass
class Answer:
    status: str
    passage: list
    question: list
    cuts: tuple | None
    span: tuple | None = None
    score: float | None = None
    eqg: bytes | None = None
    png: bytes | None = None
    places: list | None = None

    def record(self):
        def digest(data):
            return sha256(data).hexdigest() if data is not None else None

        return dict(
            status=self.status,
            passage=self.passage,
            question=self.question,
            cuts=self.cuts,
            span=self.span,
            score=self.score,
            eqg=digest(self.eqg),
            png=digest(self.png),
            places=self.places,
        )


class Model(nn.Module):
    def __init__(self, optical, language):
        super().__init__()
        self.optical = optical
        self.language = language

    @classmethod
    def restore(cls, eye_path, eye_pin, language_path, language_pin, device="cpu"):
        optics = load(eye_path, eye_pin)
        state = load(language_path, language_pin)
        n = optics["eye.basis"].shape[0]
        depth = 12 if "reader.body.11.last.bias" in state else 11
        with torch.device("meta"):
            visual = nn.ModuleDict(dict(eye=eye.Eye(n), regions=eye.Regions()))
            semantic = context.Reader(n, depth)
        visual.load_state_dict(optics, assign=True)
        semantic.load_state_dict(state, assign=True)
        return cls(visual, semantic).to(device).requires_grad_(False).eval()

    @torch.inference_mode()
    def read(self, image, question=None, *, auto=False, hard=False):
        """Pass one labelled page or a passage and a separate picture of the question."""

        def encode(picture, mode):
            return camera.scan(
                self.optical, self.language.directions, picture, auto=mode, hard=hard
            )

        passage_mode, ask_mode = (auto, auto) if isinstance(auto, bool) else auto
        doc = encode(image, passage_mode)
        if question is None:
            p, q, cuts = camera.separate(self.optical, doc)
        else:
            p, q, cuts = doc, encode(question, ask_mode), None
        if not len(p) or not len(q):
            return Answer(
                "no_passage" if not len(p) else "no_question", p.boxes, q.boxes, cuts
            )
        if len(q) > 128:
            return Answer("question_limit", p.boxes, q.boxes, cuts)
        a, b, value = self.language.passage(p.vectors, q.vectors)
        assert 0 <= a < b <= len(p) and b - a <= 128
        ink = Folio(tuple(Glyph.from_image(image.crop(box)) for box in p.boxes[a:b]))
        packet = Carrier.make(lexicon(), ink)
        pixels, places = printed(packet)
        return Answer(
            "complete",
            p.boxes,
            q.boxes,
            cuts,
            (a, b),
            value,
            packet.payload,
            pixels,
            places,
        )
