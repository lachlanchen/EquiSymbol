"""Verify complete calls and actual projected RGBA, then join private readings."""

import argparse
import base64
from collections import Counter
from io import BytesIO
import re
import time
import unicodedata
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import regex
import torch

from radial.stream_actions import Alphabet, Spellings
from radial.stream_factor_code import VisualChannel
from radial.stream_exchange import loads
from radial.stream_folio import Glyph
from radial.stream_output import output
from radial.stream_weave import Bank
from radial.stream_consult import INDEX, GUIDE, INSERT, head, attach, stock_parts, visual
from radial.stream_codec import READ, END, ASSISTANT, LIMIT as STATIC
from radial.stream_open_model import pick_indices
from radial.stream_dialogue import Turn, input_frame, encode_turn, ID_MASK, ADDRESS, split_request
from research.stream_exam_kit import load_rows, save_rows
from research.stream_history_pairs import path, P, D, checked, inputs, h, sha, read, write, VIEWS
from research.emit_stream_history import Model, LIMIT, locked, roll, show, targets, DEST, ROUTES, DEPLOY
from research.emit_stream_entry_pairs import page_digest
from research.grade_stream_entry_pairs import native_trace, same_json, partner_response

RESULT = P / "result.json"
SEED = 20261224
LATIN = regex.compile(r"[\p{Latin}\p{M}]+")
INVALID = re.compile(r"\[\s*[gG]\s*(?:[0-9]|[\]#…])")


def close(pin):
    if not pin or sha(DEST) != pin:
        raise ValueError("Missing joint output seal")
    frozen = read(DEST)
    spec = frozen["spec"]
    if locked(spec["inputs"], spec["model"]["package"], spec["model"]["numerical"]) != spec:
        raise ValueError("Model or source bindings changed")
    public = checked(spec["inputs"])
    out = []
    for i, (entry, stamp) in enumerate(zip(public["cases"], frozen["records"], strict=True)):
        data, file = targets(i)
        if sha(file) != stamp:
            raise ValueError("Replaced ledger")
        saved = read(file)
        if saved["id"] != entry["id"] or saved["spec"] != spec or not saved["invocation"]:
            raise ValueError("Mismatched record")
        pairs = list(load_rows(data, saved["file"]))
        for view, r in zip(VIEWS, pairs, strict=True):
            if (
                r["id"] != entry["id"]
                or r["question"] != entry["question"]
                or r["view"] != view
                or list(r["replies"]) != list(ROUTES)
                or (view == "drawing") != (r["photo_only"] is not None)
            ):
                raise ValueError("Missing route or input")
        out.append(pairs)
    return spec, out


def same_raster(a, b):
    return (a.width, a.height, a.rgba) == (b.width, b.height, b.rgba)


def restored(agent, rec, surface):
    wire = loads(base64.b64decode(rec["visual"], validate=True), agent.joint)
    seen = agent.joint.read(wire)
    if any(a or b for a, b in seen.errors) or any(
        not same_raster(x, y)
        for x, y in zip(seen.cells.cells, surface.drawing.surface.cells, strict=True)
    ):
        raise ValueError("Changed output pixels")
    for insert in surface.drawing.inserted:
        g = seen.cells.cells[insert.position]
        if g.digest != insert.fingerprint:
            raise ValueError("Incorrect image witness")
    return seen.cells


def fields(s):
    return LATIN.findall(unicodedata.normalize("NFC", s).casefold())


def credits(visible, reply, headword, pinyin, wanted):
    text = reply.text or ""
    stopped = reply.stop == "eos" and reply.valid_utf8
    record = reply.drawing
    name = headword in text
    readings = set(fields(pinyin))
    if not readings:
        raise ValueError("No reading recorded")
    roman = bool(readings.intersection(fields(text)))
    bad = bool(record.unbound or INVALID.search(record.projection))
    emitted = [(visible.cells[x.position], x.credit.origin) for x in record.inserted]
    matches = [
        i < len(emitted) and emitted[i][1] == "record" and same_raster(emitted[i][0], v)
        for i, v in enumerate(wanted)
    ]
    pictures = len(emitted) == len(wanted) == 2 and all(matches) and not bad
    reverse = len(emitted) == len(wanted) == 2 and all(
        same_raster(a[0], b) for a, b in zip(emitted, reversed(wanted), strict=True)
    )
    language = name and roman and stopped
    return dict(
        ended=reply.stop == "eos",
        valid=reply.valid_utf8,
        name=name,
        tone=roman,
        language=language,
        first=matches[0],
        second=matches[1],
        two=len(emitted) == 2,
        pictures=pictures,
        reversed=reverse,
        invalid_mark=bad,
        main=language and pictures,
    )


def called(shelf, c, key, field="entry"):
    doc = shelf.lookup(key, field) if key else None
    if (c["head"], c["field"], c["found"], c["evidence"]) != (
        key,
        field,
        doc is not None,
        page_digest(doc),
    ):
        raise ValueError("Changed visit")
    return doc


def examine_native(agent, q, r):
    codec = agent.model.codec
    c = r["visit"]
    a = r["raw"]
    trace = a["raw"]
    cfg = agent.model.language.cfg
    turns = [Turn("image", q.seen.view.text), Turn("user", q.question.view.text)]
    x, y = input_frame(codec, turns)
    doc = None
    context_empty = False
    if c is not None:
        request = c["raw"]
        native_trace(request, len(x))
        form = request["tokens"]
        if (
            any(s["unconstrained"] != s["token"] for s in request["steps"])
            or len(form) > LIMIT
            or request["stop"] != "eos"
        ):
            raise ValueError("Forced or incomplete lookup")
        key, field = split_request(codec, form)
        doc = called(agent.model.shelf, c, key, field)
        text = doc.text() if doc is not None else "∅"
        more = [*form, *encode_turn(codec, Turn("source", text), flags=True), ASSISTANT]
        if len(x) + len(more) > cfg.context:
            context_empty = True
        else:
            x.extend(k & ID_MASK for k in more)
            y.extend(bool(k & ADDRESS) for k in more)
    if (x, y) != (a["prompt"], a["copy"]):
        raise ValueError("Incorrect compact prompt")
    native_trace(trace, len(x))
    if any(s["unconstrained"] != s["token"] for s in trace["steps"]):
        raise ValueError("Forced reply")
    seq = trace["tokens"]
    room = cfg.context - len(x) + 1
    if not seq and context_empty:
        stop = "context"
    elif not seq or context_empty or len(seq) > min(room, LIMIT):
        raise ValueError("Incorrect context limit")
    elif c is None and seq[0] == READ:
        try:
            split_request(codec, seq)
        except ValueError:
            stop = "invalid_request"
        else:
            raise ValueError("Suppressed consultation")
    else:
        if any(k >= STATIC for k in seq[:-1]):
            raise ValueError("Invalid native content")
        if seq[-1] == END:
            stop = "eos"
        elif seq[-1] >= STATIC:
            stop = "control"
        elif len(seq) == min(room, LIMIT):
            stop = "cap" if room >= LIMIT else "context"
        else:
            raise ValueError("Missing stop")
    bank = Bank.empty().include(q.seen.folio, pick_indices(q.seen)).page(doc, agent.model.shelf)
    s = output(agent.channel, seq, stop, bank=bank)
    if not same_json(s.receipt(), a["output"]) or s.stop != trace["stop"]:
        raise ValueError("Native replay differs")
    return s, doc


def shifted_request(base, q, lib, page):
    parts, bank = attach(base, q, lib, page)
    n = len(bank.items)
    suffix = f" or a contiguous range such as [G1-G{min(3,n)}] with the correct numbers" if n > 1 else ""
    return parts, GUIDE + ("\n" + INSERT.format(ranges=suffix) if n else ""), bank


def verify(agent, partner, basis, entry, log):
    q = show(agent, entry, log["view"])
    if (
        not same_json(q.carriers, log["trace"])
        or log["folio"] != q.seen.folio.fingerprint
        or (log["reading"], log["input_kind"], log["counts"])
        != (q.seen.view.text, q.seen.kind, len(q.seen.folio))
    ):
        raise ValueError("Input image or camera state differs")
    lib = agent.model.shelf
    actual = {}

    def check(seq, parts, system="", bank=None, limit=LIMIT):
        s = partner_response(partner, agent.channel, seq, parts, system, bank, basis, limit)
        if len(s.actions) > limit:
            raise ValueError("Too many steps")
        return s

    r = log["replies"]
    s, native = examine_native(agent, q, r["native"])
    actual["native"] = s, native
    if r["stock"]["visit"] is not None:
        raise ValueError("Stock lookup")
    actual["stock"] = check(r["stock"]["raw"], stock_parts(q)), None
    full = visual(agent.model, q)
    c = r["assisted"]["visit"]
    ask = check(c["raw"], full.parts, INDEX, limit=36)
    key = head(SimpleNamespace(result=ask))
    doc = called(lib, c, key)
    actual["assisted"] = check(r["assisted"]["raw"], *shifted_request(full, q, lib, doc)), doc
    other = roll(doc)
    if other is doc:
        if r["moved"] != {"reuse": "assisted"}:
            raise ValueError("Unexpected second answer")
        actual["moved"] = actual["assisted"]
    else:
        if not same_json(r["moved"]["visit"], c):
            raise ValueError("Changed visit")
        actual["moved"] = check(r["moved"]["raw"], *shifted_request(full, q, lib, other)), other
    weak = None
    if log["view"] == "drawing":
        photo = visual(agent.model, q, camera=False, show_slots=False)
        a = log["photo_only"]
        call = check(a["call"], photo.parts, INDEX, limit=36)
        weak = head(SimpleNamespace(result=call))
        if weak != a["name"] or a["found"] != bool(weak and lib.lookup(weak)):
            raise ValueError("Wrong no-hint lookup")
    for route, (s, page) in actual.items():
        rec = r[route]
        if rec.get("reuse"):
            rec = r[rec["reuse"]]
        restored(agent, rec, s)
    return actual, weak


def grades(log, actual, weak, library, reference):
    c = reference["raw"]["c"]
    page = library.lookup(c)
    if h(page.text()) != reference["page"] or page.group != reference["family"]:
        raise ValueError("Wrong indexed head")
    wanted = []
    for item in reference["items"]:
        if item not in page.pictures:
            raise ValueError("Target drawing changed")
        with Image.open(BytesIO(library.picture(item))) as picture:
            wanted.append(Glyph.from_image(picture))
    if [v.digest for v in wanted] != reference["targets"] or log["id"] != reference["id"]:
        raise ValueError("Reference binding differs")
    scores = {}
    for k, (s, record) in actual.items():
        hit = record is not None and record.head == c
        reply = log["replies"][k]
        if reply.get("reuse"):
            reply = log["replies"][reply["reuse"]]
        visit = reply["visit"]
        scores[k] = dict(
            hit=hit,
            key=visit is not None and visit["head"] == c,
            **credits(s.drawing.surface, s, c, reference["mandarin"], wanted),
        )
    return dict(
        id=log["id"],
        view=log["view"],
        scores=scores,
        photo_key=weak == c,
        reader=log["reading"] == c,
        same_addresses=[i.address for i in actual["assisted"][0].drawing.inserted]
        == [i.address for i in actual["moved"][0].drawing.inserted],
        shifted="reuse" not in log["replies"]["moved"],
        seconds=log["seconds"],
    )


def statistics(rows):
    n = len(rows)
    if n == 0:
        raise ValueError("Empty sample")
    draw = np.random.default_rng(SEED).integers(n, size=(10000, n))
    s = [x["scores"] for x in rows]
    metrics = list(s[0]["assisted"])

    def sumarm(k, cond=lambda x: True):
        return {m: sum(1 for a in s if cond(a) and a[k][m]) for m in metrics}

    def estimate(a, b):
        margins = np.array([int(x) - int(y) for x, y in zip(a, b, strict=True)])
        lo, hi = np.percentile(margins[draw].mean(axis=1), [2.5, 97.5])
        return dict(
            n=n,
            gain=int((margins > 0).sum()),
            loss=int((margins < 0).sum()),
            delta=float(margins.mean()),
            ci=[float(lo), float(hi)],
        )

    def contrast(m, k, other):
        return estimate([a[k][m] for a in s], [a[other][m] for a in s])

    out = dict(
        n=n,
        counts={k: sumarm(k) for k in ROUTES},
        conditioned={k: sumarm(k, lambda a: a[k]["hit"]) for k in ("assisted", "moved", "native")},
        shifts=sum(x["shifted"] for x in rows),
        unchanged_selection_after_shift=sum(x["shifted"] and x["same_addresses"] for x in rows),
        both_pictures=sum(a["assisted"]["pictures"] and a["moved"]["pictures"] for a in s),
        main_vs_native=contrast("main", "assisted", "native"),
        language_vs_stock=contrast("language", "assisted", "stock"),
        pictures_vs_moved=contrast("pictures", "assisted", "moved"),
        calls={k: sum(x["seconds"][k] for x in rows) for k in rows[0]["seconds"]},
    )
    out["qualified"] = (
        n >= 24 and 2 * out["counts"]["assisted"]["main"] > n and out["main_vs_native"]["ci"][0] > 0
    )
    if rows[0]["view"] == "drawing":
        out.update(
            camera=sum(x["reader"] for x in rows),
            photo_only=sum(x["photo_key"] for x in rows),
            lookup_vs_photo=estimate([a["assisted"]["key"] for a in s], [x["photo_key"] for x in rows]),
        )
    return out


def main(pin):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    tic = time.monotonic()
    spec, replies = close(pin)
    items = inputs(spec["inputs"])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    agent, _ = Model.load(DEPLOY, expected=spec["model"]["card"], device="cpu")
    partner = VisualChannel(Alphabet.qwen(Spellings(agent.model.tiles)))
    final = []
    with torch.inference_mode():
        # All visual streams and all prompts verified before opening the answer file.
        data = [
            [verify(agent, partner, spec["model"]["basis"], item, r) for r in pair]
            for pair, item in zip(replies, items, strict=True)
        ]
        for case, k, assessments in zip(replies, read(path("original", "key")), data, strict=True):
            for log, (actual, weak) in zip(case, assessments, strict=True):
                final.append(grades(log, actual, weak, agent.model.shelf, k))
    details = {v: statistics([r for r in final if r["view"] == v]) for v in VIEWS}
    agent.close()
    if sha(DEST) != pin:
        raise ValueError("Freeze changed")
    ledger = save_rows(D / "grades.jsonl.gz", final)
    meta = Counter(y["view"] for y in final)
    elapsed = time.monotonic() - tic
    write(
        RESULT,
        dict(
            freeze=pin,
            by_view=details,
            size=meta,
            passed=all(z["qualified"] for z in details.values()),
            grade_file=ledger,
            seconds=elapsed,
        ),
    )
    print(sha(RESULT), elapsed, {v: r["counts"]["assisted"] for v, r in details.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("freeze")
    main(p.parse_args().freeze)
