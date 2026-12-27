"""Read a question visually and return drawings and spelled rows in one packet.

The headword is read from the question. A scanned title can be wrong. Expose
the opened sheet with the prediction so a reader can check both operations.
Only actual selected strips appear in the answer file.
"""

from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from radial.stream_folio import png, Folio
from . import language, reading_recipes
from .visual_dialogue import (
    field_alphabet as motor,
    field_reader,
    reading,
    reading_edition as edition,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "evidence/stream-v1/field-alphabet"
LOCAL = ROOT / ".local/stream-v1/field-alphabet"
CLOSURE = "33f9375c5a34aa8d5b6a44875fd1439f7d6caace3d6b295593922d27c33e7b5e"


def read(path, pin):
    raw = path.read_bytes()
    if not pin or sha256(raw).hexdigest() != pin:
        raise ValueError("Different release of " + path.name)
    return json.loads(raw)


def release(mode):
    if mode not in motor.MODES:
        raise ValueError("Choose ink or fixed coordinates")
    r = read(REPORT / "recount.json", CLOSURE)
    if (
        r["stage"] != "recount"
        or r["logical"] != 6144
        or r["passed"] is not True
        or not r["decision"]["eligible"]
    ):
        raise ValueError("The paired comparison has not passed")
    result = read(REPORT / "result.json", r["result"])
    if r["decision"] != result["decision"]:
        raise ValueError("Evaluation decisions differ")
    for path in [Path(motor.__file__), Path(field_reader.__file__)]:
        pin = r["bindings"][str(path.relative_to(ROOT))]
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("Quotation implementation changed")
    path = REPORT / ("fit-" + mode + ".json")
    fit = read(path, r["bindings"][str(path.relative_to(ROOT))])
    if fit["mode"] != mode or fit["trainable"] != 6590465:
        raise ValueError("Different fitted writer")
    return fit


def display(table, reply):
    """Check feedback addresses and return the original quotation with provenance."""
    bank = motor.Bank.open(table)
    rows = []
    marks = []
    actions = []
    ended = False
    if not 1 <= len(reply.records) <= motor.CAP:
        raise ValueError("Missing reveal history")
    for record in reply.records:
        j = record["action"]
        _, piece, raw = bank.transfer(j)
        if (
            ended
            or sha256(raw).hexdigest() != record["packet"]
            or piece.fingerprint != record["surface"]
            or len(piece) != record["count"]
        ):
            raise ValueError("The observed cells disagree with the address")
        actions.append(dict(j=j, packet=record["packet"], log_p=record["log_p"]))
        if j == motor.END:
            ended = True
            continue
        index = j % motor.N
        rows.append(index + 1)
        actions[-1].update(
            row=index + 1, kind="original" if j < motor.N else "spelling"
        )
        marks.extend(piece.cells)
    if (
        reply.status != "end"
        if ended
        else reply.status != "cap" or len(actions) != motor.CAP
    ):
        raise ValueError("Stop status differs")
    if Folio(tuple(marks)) != reading.opaque(reply.packet.payload):
        raise ValueError("The answer differs from the observed fields")
    status = "empty" if not marks else ("complete" if ended else "cap")
    info = dict(rows=rows, actions=actions, status=status, fallback=reply.fallback)
    if not marks:
        return info, {"empty.eqg": reply.packet.payload}
    raster, cuts = edition.printed(reply.packet)
    return dict(info, boxes=cuts), {
        "answer.eqg": reply.packet.payload,
        "answer.png": raster,
    }


class Quotations:
    """One independent quotation per call on the session's existing vision and language model."""

    def __init__(self, model, mode="ink"):
        self.model = model
        self.mode = mode
        spec = release(mode)
        self.weights = spec["weights"]
        self.eye = field_reader.locator()
        app = model._writers.app
        self.book = app.reader.library
        if self.book is None:
            raise ValueError("Open the local fit library with --shelf")
        self.book = getattr(self.book, "regular", self.book)
        with model._lock, reading_recipes.writer(app, "original") as core:
            self.writer = field_reader.Writer.restore(
                core.net, core.proc, LOCAL / (mode + ".safetensors"), self.weights, mode
            )
            if (
                sum(p.numel() for p in self.writer.model.parameters())
                != spec["trainable"]
            ):
                raise ValueError("Incomplete writer")

    def ask(self, question):
        source = self.model.see(question)
        photo = source.read().picture()
        files = {"question.png": png(photo)}
        start = monotonic()
        with self.model._lock, reading_recipes.writer(
            self.model._writers.app, "original"
        ) as core:
            plane = edition.question(core.proc, source.read())
            point, title, page, status, reply = self.writer.read(
                core.net, core.proc, self.book, self.eye, photo, plane
            )
        seconds = monotonic() - start
        info = dict(
            operation="fields",
            status=status,
            title=title.record(),
            point=point.record(),
            stop="abstain",
            complete=False,
            answer=None,
            mode=self.mode,
            weights=self.weights,
            evaluation=CLOSURE,
            seconds=seconds,
        )
        files["title.eqg"] = title.displayed.payload
        if len(title.displayed.ink):
            files["title.png"], _ = edition.printed(title.displayed)
        if page is not None:
            data, extra = display(page, reply)
            files.update(extra)
            files["reference.png"] = png(page.render()[0])
            info.update(
                status=data["status"],
                complete=data["status"] == "complete",
                stop=reply.status,
                answer=data,
                sheet=dict(title=page.title, entries=page.records(), edition="fit"),
            )
        return language._reply(info, files, {"question": source})
