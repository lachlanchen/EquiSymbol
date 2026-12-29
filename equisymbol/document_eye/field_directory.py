"""An index of image regions and nonempty CTC reading distributions.

A heading never stores an answer string. Reading a date requires opening
the selected scan and running a second visual classifier on its pixels.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import normalized_similarity
from rapidfuzz.process import cdist
from safetensors.torch import load
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio, png
from equisymbol.visible_reply import Carrier
from . import ctc_match as kernel, field_sight as eye, pages, runtime, library

FORMAT = "EquiSymbol/PrintedField/1"
BUDGET = 64
BATCH = 128
PRIMARY = "agreement"
CONTROLS = ("edit", "fixed")
METHODS = (PRIMARY, *CONTROLS)
CELLS = eye.STRIP // 4


def restore(path, expected, device="cpu"):
    source = Path(path)
    if source.is_symlink() or not source.is_file() or source.stat().st_size >= 64 << 20:
        raise ValueError("Expected the visual field reader")
    data = source.read_bytes()
    if not expected or pages.sha(data) != expected:
        raise ValueError("Changed field weights")
    reader = eye.Reader()
    reader.load_state_dict(load(data), strict=True)
    for p in reader.state_dict().values():
        if not torch.isfinite(p).all():
            raise ValueError("Invalid field weights")
    return reader.eval().requires_grad_(False).to(device)


def device(module):
    return next(module.parameters()).device


def rgb_bytes(f):
    return json.dumps(
        f, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode()


def visual(row):
    if not all(1 <= n <= 26 for n in row):
        raise ValueError("Invalid predicted letter")
    return "".join(chr(n + 96) for n in row)


def names(f):
    return dict(
        sheet=f.sheet,
        head=list(f.head),
        tag=list(f.tag) if f.tag else None,
        confidence=f.confidence,
        linked=f.linked,
    )


def masses(x):
    parts = []
    for i in range(0, len(x), BATCH):
        part = x[i : i + BATCH]
        parts.append(kernel.collision(part, part))
    return np.concatenate(parts) if parts else np.empty(0, np.float64)


@torch.inference_mode()
def detect(model, pic, page):
    image = eye.grid(pic)
    a = torch.as_tensor(image[None], device=device(model))
    z = model.locate(a)[0]
    return eye.interpret(z, pic.size, page)


@torch.inference_mode()
def read(model, images):
    out = model.word(torch.as_tensor(np.stack(images), device=device(model)))
    result = out.float().softmax(-1).cpu().numpy()
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite strip reading")
    return result


@torch.inference_mode()
def crop_code(model, pic):
    z = eye.band(pic.convert("L"), code=True)
    x = torch.as_tensor(z[None], device=device(model))
    p = model.date(x)[0].float().softmax(-1).cpu().numpy()
    if not np.isfinite(p).all():
        raise ArithmeticError("Nonfinite field reading")
    return dict(text="".join(eye.CODES[n] for n in p.argmax(-1)), cells=p.tolist())


@dataclass(frozen=True)
class Request:
    photo: Image.Image
    law: np.ndarray
    path: bytes

    @classmethod
    def take(cls, net, question):
        im = eye.question(question)
        x = eye.query_strip(im)
        q = read(net, [x])[0]
        return cls(im, q, kernel.best_path(q)[0])

    def key(self):
        return dict(
            rgb=pages.identity(self.photo),
            frames=len(self.law),
            distribution=pages.sha(self.law.tobytes()),
            reading=visual(self.path),
        )


@dataclass(frozen=True)
class Match:
    index: int | None
    score: float
    method: str
    candidates: int


def ranked(fields, indices, scores):
    return sorted(
        range(len(indices)),
        key=lambda j: (
            -float(scores[j]),
            -fields[indices[j]].confidence,
            fields[indices[j]].local(),
            int(indices[j]),
        ),
    )


def narrow(fields, readings, request, indices, all_on_sheet):
    if not len(indices):
        return indices, np.empty(0, np.float64)
    if not request.path:
        similarities = np.zeros(len(indices), np.float64)
    else:
        similarities = cdist(
            [request.path],
            [readings[i] for i in indices],
            scorer=normalized_similarity,
            dtype=np.float64,
            workers=1,
        )[0]
    if all_on_sheet or len(indices) <= BUDGET:
        return indices, similarities
    # Include the cutoff peers before breaking ties. Avoid sorting every low score.
    bound = np.partition(similarities, len(similarities) - BUDGET)[-BUDGET]
    peers = np.flatnonzero(similarities >= bound)
    picks = ranked(fields, indices[peers], similarities[peers])[:BUDGET]
    order = peers[picks]
    return indices[order], similarities[order]


def optical_scores(q, candidates, norms, edit, methods=METHODS):
    if not methods or set(methods) - set(METHODS) or len(set(methods)) != len(methods):
        raise ValueError("Unknown field rank")
    result = {}
    for name in methods:
        if name == "edit" or not len(candidates):
            scores = edit
        else:
            law = q.law if name == PRIMARY else kernel.hard_law(q.path, 27)
            scores = kernel.affinity(law, candidates, norms)
        result[name] = scores
    return result


def rectangle(box, w, h):
    return (
        isinstance(box, tuple)
        and len(box) == 4
        and all(isinstance(j, int) and not isinstance(j, bool) for j in box)
        and (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)
    )


class Directory:
    def __init__(self, pdf, state, details, fields, probs, self_mass):
        self.pdf = pdf
        self.state = state
        self.details = tuple(details)
        self.fields = tuple(fields)
        self.probs = probs
        self.self_mass = self_mass
        if not self.pdf or not self.state or not 1 <= len(details) <= 2048:
            raise ValueError("Missing page identities")
        if (
            probs.shape != (len(fields), CELLS, 27)
            or probs.dtype != np.float16
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or (np.abs(probs.sum(-1, dtype=np.float32) - 1) > 0.001).any()
        ):
            raise ValueError("Invalid stored CTC laws")
        if (
            self_mass.dtype != np.float64
            or self_mass.shape != (len(fields),)
            or not np.isfinite(self_mass).all()
            or (self_mass < 0).any()
            or (self_mass > 1 + 1e-8).any()
        ):
            raise ValueError("Unusable nonempty norms")
        self.by_page = [[] for _ in details]
        for i, item in enumerate(fields):
            if not 1 <= item.sheet <= len(details):
                raise ValueError("Address outside this volume")
            w, h = details[item.sheet - 1]["size"]
            if not rectangle(item.head, w, h) or (
                item.tag is not None and not rectangle(item.tag, w, h)
            ):
                raise ValueError("Address outside the printed page")
            if not (0 <= item.confidence <= 1 and 0 <= item.linked <= 1):
                raise ValueError("Invalid prediction")
            self.by_page[item.sheet - 1].append(i)
        if any(len(a) > 40 for a in self.by_page):
            raise ValueError("Page budget exceeded")
        self.readings = []
        for i in range(0, len(self.fields), BATCH):
            self.readings.extend(kernel.best_path(probs[i : i + BATCH]))
        self.self_mass.flags.writeable = self.probs.flags.writeable = False

    def ask(self, q, page=None, methods=(PRIMARY,), *, trace=False):
        if page is not None and (
            not isinstance(page, int)
            or isinstance(page, bool)
            or not 1 <= page <= len(self.by_page)
        ):
            raise ValueError("Choose a page in this book")
        indices = (
            np.arange(len(self.fields))
            if page is None
            else np.asarray(self.by_page[page - 1], dtype=np.int64)
        )
        keep, edit = narrow(self.fields, self.readings, q, indices, page is not None)
        scores = optical_scores(
            q, self.probs[keep], self.self_mass[keep], edit, methods
        )
        outcomes = {}
        for name, values in scores.items():
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite similarity")
            order = ranked(self.fields, keep, values)
            high = float(values[order[0]]) if order else 0.0
            win = int(keep[order[0]]) if high > 0 else None
            outcomes[name] = Match(win, high, name, len(keep))
        if trace:
            return outcomes, dict(
                indices=keep.tolist(), scores={k: v.tolist() for k, v in scores.items()}
            )
        return outcomes

    def record(self, req, match):
        if match.index is None:
            return dict(
                status="no_match",
                match=asdict(match),
                entry=None,
                reading=None,
                request=req.key(),
            )
        spot = self.fields[match.index]
        return dict(
            status="entry",
            match=asdict(match),
            entry=names(spot),
            reading=visual(self.readings[match.index]),
            request=req.key(),
            raster=self.details[spot.sheet - 1]["rgb"],
        )

    def write(self, file):
        metadata = rgb_bytes(
            dict(
                format=FORMAT,
                pdf=self.pdf,
                state=self.state,
                pages=self.details,
                entries=[names(f) for f in self.fields],
            )
        )
        np.savez_compressed(
            file,
            data=np.frombuffer(metadata, np.uint8),
            p=self.probs,
            weight=self.self_mass,
        )

    @classmethod
    def load(cls, file, pin, pdf, state):
        path = Path(file)
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > 640 * (1 << 20)
        ):
            raise ValueError("Missing visual directory")
        from .books import checksum

        digest = checksum(path)
        if not pin or pin != digest:
            raise ValueError("Damaged visual directory")
        with np.load(path, allow_pickle=False) as reader:
            data = json.loads(reader["data"].tobytes())
            if data["format"] != FORMAT or data["pdf"] != pdf or data["state"] != state:
                raise ValueError("This directory belongs to another volume or reader")
            fields = []
            for item in data["entries"]:
                item["head"] = tuple(item["head"])
                item["tag"] = tuple(item["tag"]) if item["tag"] else None
                fields.append(eye.Field(**item))
            return cls(pdf, state, data["pages"], fields, reader["p"], reader["weight"])


@torch.inference_mode()
def index(net, state, doc, pdf, progress=None):
    details = []
    fields = []
    stack = []
    strips = []

    def flush():
        if stack:
            strips.append(read(net, stack).astype("<f2"))
            stack.clear()

    for i in range(len(doc)):
        pic = library.render(doc, i)
        details.append(dict(rgb=pages.identity(pic), size=list(pic.size)))
        hits = detect(net, pic, i + 1)
        gray = pic.convert("L")
        for item in hits:
            fields.append(item)
            stack.append(eye.band(gray.crop(item.head)))
            if len(stack) == BATCH:
                flush()
        if progress is not None:
            progress(i + 1, len(fields))
    flush()
    probs = np.concatenate(strips) if strips else np.empty((0, CELLS, 27), dtype="<f2")
    return Directory(pdf, state, details, fields, probs, masses(probs))


def collect(net, im, spot, task):
    """Always transmit real ink in reading order. Never typeset the predicted letters."""
    if task not in ("entry", "date"):
        raise ValueError("Choose a heading or its date code")
    cuts = [im.crop(spot.head)]
    reading = None
    if task == "date" and spot.tag is not None:
        cuts.append(im.crop(spot.tag))
        reading = crop_code(net, cuts[-1])
    marks = Folio(tuple(Glyph.from_image(p) for p in cuts))
    packet = Carrier.make(lexicon(), marks)
    page, positions = eye.print_run.proof(marks)
    objects = {
        "answer.eqg": packet.payload,
        "answer.png": png(page),
        "heading.png": png(cuts[0]),
    }
    if len(cuts) == 2:
        objects["label.png"] = png(cuts[1])
    runtime.verify(objects["answer.eqg"], objects["answer.png"], positions, marks)
    fields = dict(
        cells=len(marks.cells),
        fingerprint=marks.fingerprint,
        unassigned=len(packet.unidentified),
        rectangles=[list(t) for t in positions],
        tag=reading,
        files={k: pages.sha(v) for k, v in objects.items()},
    )
    return fields, objects


def deliver(directory, net, request, hit, task, render):
    if task not in ("entry", "date"):
        raise ValueError("Unknown reading task")
    key = directory.record(request, hit)
    files = {"question.png": png(request.photo)}
    rec = dict(
        format=FORMAT,
        task=task,
        document=directory.pdf,
        state=directory.state,
        **key,
        output=None,
        stop="empty",
    )
    if hit.index is not None:
        spot = directory.fields[hit.index]
        im = render(spot.sheet)
        if pages.identity(im) != key["raster"]:
            raise ArithmeticError("Printed page changed since indexing")
        output, images = collect(net, im, spot, task)
        files.update(images)
        files["original.png"] = png(im)
        if task == "date" and output["tag"] is None:
            rec.update(output=output, status="no_label", stop="empty")
        else:
            rec.update(output=output, status="ready", stop="complete")
    rec["sha256"] = {k: pages.sha(b) for k, b in files.items()}
    return runtime.Envelope(rec, files)
