"""Rank every pictured passage and return the exact source rectangles of one answer.

The model sees 32 by 32 binary views only. Final marks come from the original
physical source. Even visually indistinguishable occurrences have addresses.
"""

from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio, png
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run, reading, reading_edition
from equisymbol import leaf
from equisymbol.quotes import WEIGHTS, verified

from . import canvas as cv, checkpoint, lens, navigation, pigment, routes

MAX = 8192
WINDOW = 224
ADVANCE = 160
AUDIT = "c1366a33159c2565e2a5b85d67027f13a84fe2cc3d9307fe9cb27318e499c2fd"


@dataclass(frozen=True)
class Printed:
    field: lens.Field
    bits: bytes
    status: dict | None
    # Retain an optional rendering transcript for copy and paste. It is
    # never passed to the reader, optical encoder or span selector.
    spelling: str | None = None


def print_field(value, *, question=False):
    limit = 80 if question else MAX
    surface = None
    if isinstance(value, bytes):
        tape = reading.opaque(value)
        kind = "glyphs"
    else:
        surface = value if isinstance(value, str) else lens.sheet.read(value)
        if not surface.strip() or len(surface) > limit:
            raise ValueError(f"Supply 1 to {limit} visible marks")
        table = {letter: lens.paint(letter) for letter in dict.fromkeys(surface)}
        tape = Folio(tuple(table[ch] for ch in surface))
        kind = "text" if isinstance(value, str) else "tokens"
    if not 1 <= len(tape) <= limit:
        raise ValueError(f"Supply 1 to {limit} visible marks")
    # Wider lines keep a long passage inside the lossless display budget.
    page, positions = print_run.proof(tape, width=2048 if len(tape) > 512 else 1120)
    if print_run.recover(page, positions) != tape:
        raise ArithmeticError("Source layout changed the visible marks")
    return lens.Field(tape, page, positions, None, kind, []), surface


def picture(value, base, *, question=False):
    status = surface = None
    if isinstance(value, Image.Image):
        field, status = base.field(value)
    else:
        field, surface = print_field(value, question=question)
    limit = 80 if question else MAX
    if not 1 <= len(field) <= limit:
        raise ValueError(f"Expected 1 to {limit} readable marks")
    # Flatten alpha on paper. Preserve the original marked tape for delivery.
    library = {}
    blocks = []
    for mark in field.ink.cells:
        key = mark.digest
        if key not in library:
            library[key] = cv.pressure(mark.visual(32))
        blocks.append(library[key])
    if not any(any(b) for b in library.values()):
        raise ValueError("No visible ink at reading resolution")
    return Printed(field, b"".join(blocks), status, surface)


def starts(bits):
    """Cover every contiguous run of up to 48 marks, ignoring duplicate views."""
    n, extra = divmod(len(bits), cv.CELL)
    if not 1 <= n <= MAX or extra:
        raise ValueError("Expected intact pictured marks")
    seen = {}
    for i in range(0, n, ADVANCE):
        j = min(i + WINDOW, n)
        seen.setdefault(bits[i * cv.CELL : j * cv.CELL], (i, j))
        if j == n:
            break
    return list(seen), list(seen.values())


def cut(item, offsets):
    """Translate page-specific endpoints back into the original stream."""
    lead = offsets[item["evidence"]]
    left, right = offsets[item["window"]]
    start = left + item["start"]
    stop = left + item["end"]
    if not left <= start < stop <= right or stop - start > navigation.LIMIT:
        raise ArithmeticError("The selected marks leave the reading window")
    return dict(
        evidence=lead,
        quotation=(left, right),
        answer=(start, stop),
        windows=len(offsets),
        log_evidence=item["log_window"],
        log_window=item["log_selected"],
        log_joint=item["log_joint"],
        log_best_other_window_quote=item["log_other"],
    )


def emit(doc, query, location, stamp, tic):
    """Deliver the chosen marks and enough information to verify the two decisions."""
    start, stop = location["answer"]
    choice = Folio(doc.field.ink.cells[start:stop])
    selected = doc.field.boxes[start:stop]
    issued = Carrier.make(lexicon(), choice)
    answer, rectangles = reading_edition.printed(issued)
    leaf.check_answer(doc.field.picture, selected, answer, issued.payload, rectangles)
    fields = {}
    files = {"answer.eqg": issued.payload, "answer.png": answer}
    for key, src in (("source", doc), ("question", query)):
        f = src.field
        files[key + ".eqg"] = Carrier.make(lexicon(), f.ink).payload
        files[key + ".png"] = png(f.picture)
        fields[key] = dict(
            boxes=f.boxes,
            form=f.form,
            registration=src.status,
            visible=len(f),
            projection=sha256(src.bits).hexdigest(),
        )
    files["source-marked.png"] = png(leaf.marked(doc.field.picture, selected))
    a, b = location["evidence"]
    files["evidence.png"] = png(print_run.proof(Folio(doc.field.ink.cells[a:b]))[0])
    # A displayed excerpt keeps exactly one address for every mark even if
    # the highest-scoring passage differs from the passage that supplied it.
    lo, hi = location["quotation"]
    frame, positions = print_run.proof(Folio(doc.field.ink.cells[lo:hi]))
    marked = positions[start - lo : stop - lo]
    files["excerpt.png"] = png(leaf.marked(frame, marked))
    label = None if doc.spelling is None else doc.spelling[start:stop]
    if label is not None and tuple(map(lens.paint, label)) != choice.cells:
        raise ArithmeticError("The returned spelling does not render as the quotation")
    report = dict(
        task="navigate",
        status="quoted",
        stop="interval",
        length=len(choice),
        copy=label,
        marks=len(doc.field),
        fields=fields,
        location=location,
        boxes=selected,
        positions=rectangles,
        limit=navigation.LIMIT,
        projection="32 px page and question silhouettes with raw source copies",
    )
    return leaf.finish(report, files, stamp, tic)


@dataclass
class Reader:
    base: pigment.Reader
    model: navigation.Navigator
    stamp: dict

    @torch.inference_mode()
    def read(self, passage, question):
        tic = perf_counter()
        q = picture(question, self.base, question=True)
        p = picture(passage, self.base)
        views, offsets = starts(p.bits)
        item, _ = routes.read(self.base.base.room, self.model, views, q.bits, batch=8)
        return emit(p, q, cut(item, offsets), self.stamp, tic)


@dataclass
class Optics:
    room: cv.Room
    scanner: object = None


def parameters(language):
    """Share frozen tensors by reference. Only the learned upper layers are private."""
    if language.training or any(p.requires_grad for p in language.parameters()):
        raise ValueError("Expected a frozen shared language body")
    stack = language.reader
    adapted = {
        id(p)
        for mod in (*stack.body[navigation.DEPTH :], stack.ends)
        for p in mod.parameters()
    }
    shared = {
        id(p): p
        for p in (*language.parameters(), *language.buffers())
        if id(p) not in adapted
    }
    separate = deepcopy(language, memo=shared)
    return navigation.Navigator(separate).to(language.marker.device)


def room_for_training_state(root):
    """The original optical alphabet. Neither target wording nor training pages are loaded."""
    origin = verified("reading-on", "recount", checkpoint.AUDIT)
    score = verified("reading-on", "result", origin["result"])
    seal = verified("reading-on", "seal", score["seal"])
    # The training receipt binds the optical table through its preflight.
    # The output seal binds terminal fits, never a freestanding table.
    state = verified("reading-on", "follow", seal["fits"]["follow"])
    pre = verified("reading-on", "preflight", state["preflight"])
    data = verified("reading-on", "roster", seal["roster"])
    if not (
        origin["matched"]
        and pre["roster"] == state["roster"] == seal["roster"]
        and state["examples"] == 2 * data["schedule"]
        and state["decisions"] == 2 * pre["decisions"]
        and state["parameters"] == score["parameters"]["follow"]
    ):
        raise ValueError("Unknown base or glyph bank")

    def array(receipt, part):
        name = part + ".npy"
        return np.load(
            cv.digest(root / "reading-on" / name, receipt["files"][name]),
            allow_pickle=False,
        )

    desk = leaf.restore("cpu", study=True, state_dir=root)
    table = cv.Room.make(
        desk.reader.model,
        array(data, "tiles"),
        array(data, "columns"),
        torch.from_numpy(array(pre, "additional")),
    )
    return Optics(table), desk.stamp


def writing_origin(writer):
    """Verify the enclosing writer and return the original shared reader's stamp."""
    live = writer.base
    full, reader = live.stamp, live.desk.stamp
    if not (
        full.get("writing_audit") == checkpoint.AUDIT
        and full.get("writing") == "follow"
        and full.get("reader_coefficients") == reader["coefficients"]
        and full.get("coefficients")
        == reader["coefficients"] + sum(p.numel() for p in live.writer.parameters())
        and all(full.get(k) == reader[k] for k in ("reader", "eye"))
    ):
        raise ValueError("Unknown visual writing release")
    return reader


def load(writer=None, *, state_dir=None):
    """Use only the committed terminal model after qualification on new questions."""

    def get(key, pin):
        return verified("reading-navigation", key, pin)

    report = get("recount", AUDIT)
    assessment = get("result", report["result"])
    seal = get("seal", assessment["seal"])
    issued = get("write", seal["write"])
    runs = get("pickup", issued["pickup"])
    weights = get("predict", runs["fits"]["predict"])
    if not (
        report["verified"]
        and report["decision"] == assessment["decision"]
        and report["decision"]["eligible"]
        and report["decision"]["outcomes"]["quotation"]
        and report["outputs"] == seal["outputs"] == issued["outputs"]
        and runs["rows"] == assessment["questions"] == issued["questions"]
        and seal["source"] == runs["reserve"] == issued["source"]
        and weights["forecast_weight"] == 0.25
    ):
        raise ValueError("The evidence and quotation experiment did not qualify")
    root = Path(state_dir or WEIGHTS)
    if writer is None:
        optics, origin = room_for_training_state(root)
        base = pigment.Reader(optics)
    else:
        base = writer
        origin = writing_origin(base)
    room = base.base.room
    if (
        origin["coefficients"] != 85836590
        or len(room.basis) - 1 != weights["parameters"]["basis_rows"]
    ):
        raise ValueError("Unexpected visual reader")
    signature = weights["files"]["predict.safetensors"]
    model = parameters(room.reader.language)
    model.install(
        cv.answer.load(root / "reading-navigation" / "predict.safetensors", signature)
    )
    fit = weights["parameters"]
    total = sum(p.numel() for p in model.parameters()) + sum(
        p.numel() for p in room.reader.optical.parameters()
    )
    buffers = sum(p.numel() for p in room.reader.buffers())
    if (total, buffers, sum(p.numel() for p in model.adapted().values())) != (
        fit["total"],
        fit["direction_buffers"],
        fit["adapted"],
    ):
        raise ValueError("Different reading model")
    stamp = dict(
        name="Visual passage and quotation reader",
        audit=AUDIT,
        eye=origin["eye"],
        reader=origin["reader"],
        weights=signature,
        parameters=total,
        coefficients=total + buffers,
        basis_rows=len(room.basis) - 1,
        research_only=True,
    )
    return Reader(base, model.eval().requires_grad_(False), stamp)
