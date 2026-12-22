"""Read short questions visually. Preserve the first answer, every revision and its marks."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

import torch
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from equisymbol.visible_reply import Carrier

from . import exchange, ink, reading, reconsider, surface
from .shared_reader import SUFFIX


VIEWS = ("first", "detail", "adaptive")


def request(sheet):
    """An anonymous glyph or page is presented intact. Never infer a transcript."""
    s = sheet.spelling()
    if s is not None and not s.endswith(SUFFIX):
        try:
            return reconsider.printed(s), True
        except ValueError:
            # An out-of-bank code tile must survive the attempted reflow.
            pass
    return sheet.picture(), False


def retain(line, where="", *, final):
    main = Carrier.receive(lexicon(), line.displayed.payload)
    if main.corrections or main.ink != line.displayed.ink:
        raise ValueError("Unrecoverable answer")
    raw = Carrier.make(lexicon(), line.raw)
    files = {
        where + "answer.eqg": main.payload,
        where + "decisions.eqg": raw.payload,
        where + "answer.png": exchange.preview(main.ink),
    }
    if final:
        files["decisions.png"] = exchange.preview(raw.ink)
    return files


def timing_free(decision):
    return {k: v for k, v in decision.items() if not k.endswith("_s")}


@dataclass(frozen=True)
class Response:
    about: dict
    source: reading.Input
    question: reading.Input
    shown: Image.Image
    appended: bool
    view: str
    trace: dict
    answers: dict[str, surface.Answer]

    def __post_init__(self):
        d = self.trace["choice"]
        permitted = {self.view} if self.view != "adaptive" else {"first", d["action"]}
        best = d["action"] if d["accept"] else "first"
        if (
            set(self.answers) != permitted
            or not self.answers
            or self.view not in VIEWS
            or not permitted <= set(reconsider.VIEWS)
            or d["final"] != best
            or best not in self.answers
        ):
            raise ValueError("Inconsistent visual history")
        if self.view == "adaptive":
            if (
                self.about.get("policy") is None
                or not math.isfinite(d["values"]["local"])
                or not math.isfinite(d["values"]["detail"])
            ):
                raise ValueError("Missing fitted policy")
        for k, v in self.answers.items():
            if v.record() != self.trace[k]["answer"]:
                raise ValueError("Answer outside recorded path")

    @property
    def final(self):
        return self.trace["choice"]["final"]

    @property
    def answer(self):
        return self.answers[self.final]

    def export(self):
        picture = self.source.picture()
        files = retain(self.answer, final=True)
        entries = {"question": self.question, "page": self.source}
        for key, sheet in entries.items():
            files.update({key + "/" + k: v for k, v in sheet.assets().items()})
            files[key + ".png"] = png(sheet.picture())
        files["request.png"] = png(self.shown)
        for k, v in self.answers.items():
            if k != self.final:
                files.update(retain(v, k + "/", final=False))
        if "local" in self.answers:
            left, top, right, bottom = self.trace["crop"]
            if not (
                0 <= left < right <= picture.width
                and 0 <= top < bottom <= picture.height
            ):
                raise ValueError("Unsupported detail geometry")
            crop = picture.crop((left, top, right, bottom))
            files["detail.png"] = png(crop)
            files["detail.eqg"] = Carrier.make(
                lexicon(), Folio((Glyph.from_image(crop),))
            ).payload
        info = dict(
            version="survey/1",
            mode=self.view,
            model=self.about,
            inputs={k: v.inspect() for k, v in entries.items()},
            stop=self.answer.stop,
            complete=self.answer.complete,
            text=self.answer.text,
            answer=self.answer.record(),
            trace=self.trace,
            final=self.final,
            path="vision",
            appended=self.appended,
            prompt_sites=self.trace[self.final]["sites"],
            printed=ink.visual_hash(self.shown),
            source=ink.visual_hash(picture),
            files={k: sha256(v).hexdigest() for k, v in files.items()},
        )
        return info, files

    def save(self, folder):
        info, files = self.export()
        exchange.save(folder, info, files)
        return info


class Eye(reconsider.Reader):
    """Reuse the instrumented reader's own layer and word matcher under its lock."""

    def __init__(self, base, words, finder):
        if (
            words.reader is not base
            or base.about.get("arm") != "ink"
            or words.mode != "distribution"
        ):
            raise ValueError("Use the same adapted model for the map and the reader")
        self.reader = base
        self.eye = words
        self.finder = finder
        self.search = finder.net

    @torch.inference_mode()
    def question(self, sheet, source, view, *, policy=None, pin=None):
        if view not in VIEWS:
            raise ValueError("Choose first, detail or adaptive")
        shown, appended = request(sheet)
        image = source.picture()
        if view == "adaptive":
            if not (policy and pin and policy.kind == "full"):
                raise ValueError("Adaptive readings need the optional fitted policy.")
            trace, replies = self.read(image, shown, policy=policy)
        else:
            result = self.direct(image, shown, name=view)
            trace = {
                view: dict(
                    answer=result.answer.record(),
                    sites=len(result.request.ids),
                    reading_s=result.seconds,
                    path=result.path,
                    grids=[
                        list(reconsider.field.shape(p)) for p in result.request.planes
                    ],
                ),
                "choice": dict(final=view, action=view, accept=view != "first"),
            }
            replies = {view: result.answer}
        about = dict(self.reader.about, policy=pin if view == "adaptive" else None)
        if view == "adaptive":
            components = dict(about["components"], word_head=self.eye.count)
            components.update(
                {"search_" + k: v for k, v in self.finder.components.items()}
            )
            about.update(
                components=components,
                parameters=sum(components.values()),
                optical_weights=self.finder.pins,
                word_weights=self.eye.pin,
            )
        return Response(about, source, sheet, shown, appended, view, trace, replies)
