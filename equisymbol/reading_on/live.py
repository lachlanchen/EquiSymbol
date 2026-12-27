"""One shared reader for excerpts, choices and autonomous writing.

Composition starts with an empty page and ends on the learned stop or a
reported length limit. The trace records the strongest individual origin,
which need not outweigh all other origins taken together.
"""

from io import BytesIO
from time import perf_counter

from PIL import Image
import torch

from radial.stream_folio import Folio, png
from radial.ilm.tokens import lexicon
from equisymbol import leaf
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run, reading_edition
from . import canvas as cv, lens, model as m


def visible(page, record):
    glyphs = Folio(tuple(page.mark(v) for v in record["marks"]))
    issued = Carrier.make(lexicon(), glyphs)
    image, places = reading_edition.printed(issued)
    with Image.open(BytesIO(image)) as rendered:
        if print_run.recover(rendered, places) != glyphs:
            raise ArithmeticError("Changed output pixels")
    if record["length"] != len(places) or len(record["trace"]) != len(places) + 1:
        raise ArithmeticError("Incomplete output trace")
    routes = []
    attention = {"source": [], "question": []}
    for i, entry in enumerate(record["trace"]):
        glyph, route, ptr, prob, witness, draw, total, gate = entry
        role = ("draw", "jump", "continue")[route]
        terminal = i == len(places)
        info = dict(
            op=role,
            mass=prob,
            component=witness,
            drawing=draw,
            p_draw_given_output=draw / prob,
            normalization=total,
            gate=gate,
        )
        if terminal:
            if (glyph == 0) != (record["stop"] == "eos"):
                raise ArithmeticError("Lost stop decision")
            info.update(kind=record["stop"])
        else:
            if glyph != record["marks"][i]:
                raise ArithmeticError("Changed mark")
            info.update(
                kind="mark",
                image=glyphs.cells[i].digest,
                rect=places[i],
                local=glyph >= len(page.room.basis),
            )
        if route:
            what, j, box = page.address(ptr)
            match = page.q if what == "question" else page.p
            if page.mark(glyph) != match.ink.cells[j]:
                raise ArithmeticError("Evidence does not match mark")
            info.update(field=what, index=j, box=box)
            if not terminal:
                attention[what].append(box)
            if route == 2:
                field, prior = page.position(ptr - 1)
                if (
                    not i
                    or field != what
                    or j != prior + 1
                    or match.ink.cells[prior] != glyphs.cells[i - 1]
                ):
                    raise ArithmeticError("Continuation crosses a boundary")
        elif ptr != -1 or glyph >= len(page.room.basis):
            raise ArithmeticError("Impossible drawing")
        routes.append(info)
    return issued.payload, image, routes, attention


class Reader:
    def __init__(self, desk, room, writer, stamp, scanner=None):
        if desk.reader.model is not room.reader or writer.size != len(room.basis):
            raise ValueError("All tasks must share the same eye and language state")
        if writer.training or room.reader.training:
            raise ValueError("Use evaluation weights")
        self.stamp = stamp
        self.desk = desk
        self.room = room
        self.writer = writer
        self.scanner = scanner

    @torch.inference_mode()
    def read(
        self,
        passage,
        question=None,
        choices=(),
        *,
        compose=False,
        fixed=False,
        limit=m.LIMIT,
    ):
        if not isinstance(compose, bool) or not isinstance(fixed, bool):
            raise ValueError("Invalid reading mode")
        if not compose:
            return self.desk.read(passage, question, choices, fixed=fixed)
        if choices:
            raise ValueError("Choose one of the printed options or write freely")
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= m.LIMIT
        ):
            raise ValueError("Use up to 96 marks")
        tic = perf_counter()
        p, q = lens.fields(self.room.reader, passage, question, self.scanner)
        page = lens.Page.open(self.room, p, q)
        src, lengths, counts = cv.inputs(
            [(page.passage, page.question)], self.room.device
        )
        enc = m.features(self.room.reader.language, page.basis, src, lengths, counts)
        paths = self.writer.generate(page.basis, src, enc, limit=limit)
        (rec,) = cv.unpack(paths, limit)
        payload, img, routes, attn = visible(page, rec)
        output = {"answer.eqg": payload, "answer.png": img}
        obs = {}
        for key, field in (("source", p), ("question", q)):
            output[key + ".eqg"] = Carrier.make(lexicon(), field.ink).payload
            output[key + ".png"] = png(field.picture)
            output[key + "-marked.png"] = png(leaf.marked(field.picture, attn[key]))
            obs[key] = dict(
                form=field.form, boxes=field.boxes, reliability=field.reliability
            )
        report = dict(
            status="complete" if rec["stop"] == "eos" else "cap",
            stop=rec["stop"],
            length=rec["length"],
            task="compose",
            marks=len(p),
            fields=obs,
            boxes=attn["source"],
            trace=routes,
            local_shapes=len(page.local),
            limit=limit,
        )
        return leaf.finish(report, output, self.stamp, tic)


def restore(device="cpu", *, arm="follow", state_dir=None):
    from .checkpoint import load

    return load(device, arm, state_dir)
