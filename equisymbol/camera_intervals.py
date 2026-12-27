"""Choose visual intervals at reading scale and cut them on the original photo.

The scanner and language states are unchanged. Image queries can use the same
API as ink_span.Model. Each adaptive row gets a second pass on its own pixels.
"""

from itertools import groupby
import numpy as np
import torch
from .ink_span import answer, camera
from .visible_reply import Carrier
from .visual_dialogue.reading_edition import printed
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon


def source_cuts(image, positions):
    """Return one source rectangle per original prediction without resampling."""
    if not positions:
        return []
    if image.mode != "RGB":
        if "A" in image.getbands() or "transparency" in image.info:
            from PIL import Image

            background = Image.new("RGBA", image.size, "white")
            background.alpha_composite(image.convert("RGBA"))
            image = background
        image = image.convert("RGB")
    result = []
    for (y, h), rows in groupby(positions, lambda box: (box[1], box[3])):
        row = list(rows)
        if not 0 <= y < h <= image.height or any(
            not 0 <= x < w <= image.width for x, _, w, _ in row
        ):
            raise ValueError("Coordinates must lie inside the photograph")
        # Preserve edges visible in even one channel, including coloured antialiasing.
        ink = 255 - np.asarray(image.crop((0, y, image.width, h))).min(2)
        width = np.array([w - x for x, _, w, _ in row], dtype=np.int64)
        centers = np.array([(x + w) // 2 for x, _, w, _ in row], dtype=np.int64)
        if len(row) > image.width:
            # No legal grid with one column per prediction.
            result.extend(row)
            continue
        # Integer projection may put two estimates in the same column.
        order = np.arange(len(row), dtype=np.int64)
        centers = order + np.clip(
            np.maximum.accumulate(centers - order), 0, image.width - len(row)
        )
        cuts = camera.split_line(ink, centers, width)
        if not cuts:
            result.extend(row)
            continue
        result.extend((x, y, w, h) for x, w in cuts)
    assert len(result) == len(positions)
    return result


def recut(image, seq):
    return camera.Sequence(
        source_cuts(image, seq.boxes), seq.vectors, seq.layout, seq.reliability
    )


def scan(net, image, mode, hard=False):
    seq = camera.scan(net.optical, net.language.directions, image, auto=mode, hard=hard)
    return recut(image, seq) if mode else seq


def draw(net, image, p, q, cuts):
    if not len(p) or not len(q):
        return answer.Answer(
            "no_passage" if not len(p) else "no_question", p.boxes, q.boxes, cuts
        )
    if len(q) > 128:
        return answer.Answer("question_limit", p.boxes, q.boxes, cuts)
    a, b, value = net.language.passage(p.vectors, q.vectors)
    assert 0 <= a < b <= len(p) and b - a <= 128
    ink = Folio(tuple(Glyph.from_image(image.crop(box)) for box in p.boxes[a:b]))
    packet = Carrier.make(lexicon(), ink)
    pixels, places = printed(packet)
    return answer.Answer(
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


class Model(answer.Model):
    """The same optical and language checkpoints with separately lifted cuts."""

    @torch.inference_mode()
    def read(self, image, question=None, *, auto=False, hard=False):
        page_mode, ask_mode = (auto, auto) if isinstance(auto, bool) else auto
        if not (page_mode or (question is not None and ask_mode)):
            return super().read(image, question, auto=auto, hard=hard)
        doc = scan(self, image, page_mode, hard)
        if question is None:
            p, q, cuts = camera.separate(self.optical, doc)
        else:
            p, q, cuts = doc, scan(self, question, ask_mode, hard), None
        return draw(self, image, p, q, cuts)
