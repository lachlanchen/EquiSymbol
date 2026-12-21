"""Read an editable sheet, a glyph stream, or a typed request with one full decoder.

The model receives neither supplied transcriptions nor private answer tables.
The same physical reply is used for feedback, export and the next question.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from threading import RLock

import torch
from radial.stream_folio import png

from . import (
    exchange,
    foveal,
    ink,
    intake,
    layout,
    network,
    print_page,
    printed_question,
    prompt,
    reading,
    session,
    surface,
)
from . import reading_field as f


def describe_gaze(gaze):
    if gaze is None:
        return None
    return dict(
        **gaze.view,
        probability=gaze.probability.tolist(),
        unidentified=bool(gaze.glyph.unidentified),
        pixels=ink.visual_hash(gaze.crop),
        note="Sampling density predicts where to enlarge. A region may contain irrelevant material.",
    )


@dataclass
class Reply:
    about: dict
    turn: reading.Turn
    mode: str
    limit: int
    grids: tuple
    gaze: foveal.Sight | None = None

    @property
    def answer(self):
        return self.turn.result.answer

    def export(self):
        manifest, assets = self.turn.export(self)
        manifest.update(
            version="sightline/1",
            mode=self.mode,
            grids=self.grids,
            limit=self.limit,
            complete=self.answer.complete,
            region=describe_gaze(self.gaze),
        )
        if self.gaze is not None:
            assets["region.eqg"] = self.gaze.glyph.payload
            assets["region.png"] = png(self.gaze.crop)
            manifest["files"].update(
                {k: sha256(assets[k]).hexdigest() for k in ("region.eqg", "region.png")}
            )
        return manifest, assets

    def save(self, path):
        metadata, data = self.export()
        exchange.save(path, metadata, data)
        return metadata


@torch.inference_mode()
def write(net, request, limit, before_feedback):
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 512:
        raise ValueError("Select between 1 and 512 visual decisions")
    first = f.prefill(net, request)
    if limit == f.CAP:
        return f.answer(net, first, before_feedback=before_feedback)
    pen = surface.Surface(before_feedback=before_feedback)
    hidden, cache, mask, pos = first.last, first.cache, first.mask, first.pos
    if cache is None or cache.get_seq_length() != len(request.ids):
        raise ValueError("Incomplete visual prefill")
    for t in range(limit):
        address = pen.step(net.lm_head(hidden)[0].float().cpu().numpy())
        if pen.closed or t + 1 == limit:
            break
        step = network.next_input(
            mask, pos, torch.tensor([[address]], device=hidden.device)
        )
        out = net.model(**step, past_key_values=cache, use_cache=True)
        hidden = out.last_hidden_state[:, -1]
        cache = out.past_key_values
        mask, pos = step["attention_mask"], step["position_ids"]
    return pen.finish()


def native(proc, query, source, document, mode, sight):
    """Compile either a natural question or a short document request."""
    # Only an exact pixel-to-token round trip authorizes the lexical path.
    line = None if sight else query.lexical(proc.tokenizer)
    direct = line is not None
    if document and (source is None or not direct):
        raise ValueError(
            "Short document mode takes a page and a readable text or alphabet question. Use conversation for a photographed question."
        )
    views = []
    if source is not None:
        views.append(f.plane(proc, source.picture(), foveal.UNIFORM[mode]))
    if not direct:
        views.append(
            f.plane(
                proc,
                query.picture(),
                384 if source is not None else foveal.UNIFORM[mode],
            )
        )
        line = prompt.SINGLE if len(views) == 1 else prompt.DOUBLE
    if document:
        line = f.ROLE + line
    ids = prompt.script(
        proc.tokenizer, [None] * len(views) + [line], [v.length for v in views]
    )
    return prompt.Prompt(ids, tuple(views)), direct


class Reader:
    """The page and the request are both instances of reading.Input."""

    def __init__(self, net, proc, metadata, *, eye=None, field=None, approved=None):
        self.net, self.proc = net, proc
        self.camera = print_page.Camera(
            "photo", eye=eye if eye is not None else printed_question.Eye()
        )
        self.field = field
        self.allowed = frozenset(approved or ())
        if self.allowed - {"field", "variable"} or self.allowed and field is None:
            raise ValueError("A trained spatial reader is missing")
        self.about = dict(metadata, views=sorted([*foveal.UNIFORM, *self.allowed]))
        self.lock = RLock()

    def inspect(self, value):
        """For a photograph, separate predicted regions and the rest of the ink."""
        with self.lock:
            if isinstance(value, bytes):
                item = self.camera.ingest(value)
                # Remove auxiliary optical observations at the model boundary.
                page = item.page
                return reading.take(layout.Page(page.paper, page.words, page.places))
            return reading.take(value)

    def compose(self, *parts):
        if not parts:
            raise ValueError("Ask a question")
        if len(parts) == 1:
            return self.inspect(parts[0])
        return intake.splice(self.proc, *parts)

    def read(
        self,
        *question,
        page=None,
        document=False,
        mode="whole",
        sight=False,
        limit=None,
        before_feedback=None,
    ):
        with self.lock:
            q = self.compose(*question)
            thought = None
            length = limit if limit is not None else (f.CAP if document else 192)
            source = None if page is None else self.inspect(page)
            if document and length != f.CAP:
                raise ValueError("The measured document reader uses 64 decisions")
            if mode in foveal.UNIFORM:
                req, direct = native(self.proc, q, source, document, mode, sight)
            elif mode in self.allowed:
                line = q.lexical(self.proc.tokenizer)
                if not document or sight or source is None or line is None:
                    raise ValueError(
                        "A second view needs a document and a question that can be read back exactly"
                    )
                direct = True
                picture = source.picture()
                if mode == "variable":
                    req, thought = foveal.prepare(
                        self.net, self.proc, picture, line, mode, self.field
                    )
                else:
                    thought = foveal.attend(
                        self.net, self.proc, picture, line, self.field
                    )
                    box, mass = f.window(thought.probability, picture.size)
                    thought.crop = picture.crop(box)
                    thought.view = dict(box=box, fixed_mass=mass)
                    thought.glyph = f.preserve(thought.crop)
                    req = f.ask(
                        self.proc,
                        line,
                        thought.coarse,
                        f.plane(self.proc, thought.crop, f.ZOOM),
                    )
                # These tensors belong to a single inference, not to the reply.
                thought.observations = thought.coarse = None
            else:
                raise ValueError("This viewing policy is not available")
            answer = write(self.net, req, length, before_feedback)
            result = session.Result(
                answer,
                q.lexical(self.proc.tokenizer)
                if direct
                else session.View(q.picture(), req.planes[-1], q.page, q.glyphs),
                "sightline",
                len(req.ids),
                0,
                False,
                False,
            )
            return Reply(
                self.about,
                reading.Turn(q, source, direct, result),
                mode if req.planes else "alphabet",
                length,
                tuple(map(f.shape, req.planes)),
                thought,
            )
