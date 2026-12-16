"""Compare the Studio exchange with a separate native model and raw decisions.

Use the earlier parent for preflight. The later replay cohorts require
their own completed result receipts. Keep the complete local exchanges
and operator catalogue out of the public report.
"""

from __future__ import annotations
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from time import perf_counter
import sys

import orjson
from PIL import Image
import torch

from equisymbol.continuation import History, Continuation
from equisymbol.quotation import restore
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Glyph, Folio
from radial import stream_ink_desk as studio
from radial.stream_ink_sheet import unpack
from research.glyph_law import inputs as src, emit, translations
from research.glyph_law.future import emit as later, translations as upcoming
from research.glyph_law.quotation import data as qd, compare, emit as quotation
from research.stream_legend import read, write, sha
from research.check_ink_wheel import PUBLIC as FOLDER, LOCAL as HOME, MARK

PHOTO = "ac33283ac302b93c547fe3522fd825df66c54cab4cccec13c105b8d366fa333e"

PUBLIC = FOLDER / "studio"
LOCAL = HOME / "studio"
PROTOCOL = "f0a172c723d6725576bf864bb9ff4b35c32ea53e4f19b3e4f258e63ccda9d810"
QUESTION = "Translate into English.\n这是一张图片。"
OPTIONS = {"prior": ("address",), "base": emit.VISUAL, "future": later.VISUAL, "quotation": qd.ARMS}
CODE = (
    "radial/stream_ink_desk.py",
    "radial/stream_library_desk.py",
    "radial/ilm/checkpoint.py",
    "equisymbol/continuation.py",
    "equisymbol/quotation.py",
    "equisymbol/writer.py",
    "radial/desk/writer.html",
    "radial/desk/writer.js",
    "radial/desk/writer.css",
)


def signed(mode, pin):
    if mode == "prior":
        assert emit.validated("address", pin) == studio.WEIGHTS
        return {"address": dict(release=pin)}
    if mode == "quotation":
        item = qd.checked(compare.RESULT, pin)
        assert item["code"] == sha(compare.__file__)
        return quotation.check(item["freeze"])[1]
    scorer, owner = (translations, emit) if mode == "base" else (upcoming, later)
    report = qd.checked(scorer.RESULT, pin)
    assert report["code"] == sha(scorer.__file__)
    return owner.check("translations", report["source"])[1]


def config(arm, pin):
    if arm == "address":
        emit.validated(arm, pin)
        return "Address"
    layer = arm in qd.ARMS
    net = "shared" if layer else arm
    root = "future" if net in later.VISUAL else ""
    file = (src.LOCAL / root / net / "writer.safetensors").resolve(strict=True)
    fit = read(src.PUBLIC / root / net / "fit.json")
    assert fit["weights"] == sha(file)
    out = dict(name=arm.capitalize(), path=str(file), weights=fit["weights"])
    if layer:
        r = quotation.validated(arm, pin)
        assert r["base"] == fit["weights"]
        out.update(overlay=str(quotation.fit.patch(arm).resolve(strict=True)), patch=r["weights"])
    else:
        assert sha(src.PUBLIC / root / net / "fit.json") == pin
    if arm == "repeat":
        out["projection"] = str(src.PAPER.resolve(strict=True))
    return out


def direct(arm, pin):
    if arm in qd.ARMS:
        p, params = emit.restore("shared", qd.PARENT, "cpu")
        r = quotation.validated(arm, pin)
        restore(p.writer.model, r["base"], quotation.fit.patch(arm).read_bytes(), r["weights"])
        assert src.state(p.writer.model) == r["variant"]
    else:
        origin = later if arm in later.VISUAL else emit
        p, params = origin.restore(arm, pin, "cpu")
    return Continuation(p), params


def checksum(value):
    return sha256(
        orjson.dumps(value, option=orjson.OPT_SORT_KEYS | orjson.OPT_SERIALIZE_NUMPY)
    ).hexdigest()


def choose(history, mark):
    # First nonempty event, keeping preceding controls.
    for step, e in enumerate(history.events):
        if e not in ("field", "lookup"):
            return history, step + 1, False
    return History(Folio((mark,)), (1,)), 1, True


def compare_output(expected, one, prior, pure):
    r = expected.reply
    assert one["answer"]["stop"] == r.stop and one["answer"]["fingerprint"] == r.visual.fingerprint
    if r.visual.cells:
        assert unpack(b64decode(one["answer"]["file"])) == r.visual
    assert one["anonymous"] == pure
    assert one["decisions"] == r.trace["events"]
    assert one["suffix"] == list(History.from_reply(r).events)
    assert one["question"]["working"]["fingerprint"] == expected.question.working.visual.fingerprint
    assert one["prior"]["fingerprint"] == prior.visual.fingerprint
    assert one["prior"]["events"] == list(prior.events)
    assert studio.stored(one["history"]) == prior.extend(r)
    assert one["profile"]["weights"] == r.trace["weights"]
    if pure:
        assert one["readback"] == "none"
        for group in ("question", "answer"):
            assert not {"letters", "tokens", "interpretation"}.intersection(one[group])
    else:
        assert one["answer"]["letters"] == list(expected.spelling().cells)
    return dict(
        cells=one["answer"]["count"],
        decisions=len(one["decisions"]),
        stop=r.stop,
        pictures=r.visual.fingerprint,
        events=checksum(one["decisions"]),
        history=one["history"]["manifest"]["checksum"],
        milliseconds=one["timing"]["write"] * 1000,
    )


def replay(key, service, arm, release, previous, folder):
    def called(name, text=False, edit=False, borrow=False, pure=False):
        message = dict(
            op="inkwriter",
            method="write",
            model=key,
            question=dict(
                parts=[dict(text=QUESTION) if text else dict(tokens=vocabulary().encode(QUESTION))]
            ),
            anonymous=pure,
            limit=48,
        )
        if edit:
            message.update(
                history=studio.transmitted(available),
                through=n,
                edits=[dict(at=0, put=dict(mark=studio.library.encode(MARK.read_bytes())))],
            )
        if borrow:
            message.update(history=studio.transmitted(previous), through=len(previous.events))
        reply = service.request(orjson.loads(orjson.dumps(message)))
        data = orjson.dumps(reply, option=orjson.OPT_SERIALIZE_NUMPY)
        (folder / (arm + "-" + name + ".json")).write_bytes(data)
        return orjson.loads(data)

    p, numbers = direct(arm, release)
    query = p.prepare(QUESTION)
    first = p.write(query, maximum=48, pictures_only=False)
    a = called("initial", text=True)
    assert a["parameters"] == numbers["writer"]
    readings = {"initial": compare_output(first, a, History(), False)}
    plain = called("tokens")
    readings["tokens"] = compare_output(first, plain, History(), False)
    hidden = called("hidden", text=True, pure=True)
    readings["hidden"] = compare_output(first, hidden, History(), True)
    original = History.from_reply(first.reply)
    with Image.open(BytesIO(MARK.read_bytes())) as im:
        replacement = Glyph.from_image(im.convert("RGBA")).anonymous()
    # If the model emitted no ink, supply a distinct public mark as a seed.
    other = Glyph.from_image(Image.new("RGBA", (12, 8), (61, 93, 37, 255))).anonymous()
    available, n, supplied = choose(original, other)
    before = available.through(n)
    modified = before.replace(0, replacement)
    assert before != modified
    continued = p.write(query, history=modified, maximum=48, pictures_only=True)
    edit = called("modified", text=True, edit=True, pure=True)
    readings["modified"] = compare_output(continued, edit, modified, True)
    if previous is not None:
        imported = p.write(query, history=previous, maximum=48, pictures_only=True)
        borrowed = called("borrowed", text=True, borrow=True, pure=True)
        readings["borrowed"] = compare_output(imported, borrowed, previous, True)
    report = dict(
        profile=a["profile"],
        parameters=numbers,
        supplied=bool(supplied),
        through=n,
        before=before.visual.fingerprint,
        after=modified.visual.fingerprint,
        channel=first.question.working.visual.fingerprint,
        results=readings,
    )
    return report, modified


def main(mode, pin):
    timer = perf_counter()
    cg = src.bounds(8, False)
    doc = PUBLIC / (mode + ".json")
    folder = LOCAL / mode
    if doc.exists() or folder.exists():
        raise FileExistsError("Preserve all release records")
    assert sha(PUBLIC / "protocol.md") == PROTOCOL and sha(MARK) == PHOTO
    signed_rows = signed(mode, pin)
    enroll = OPTIONS[mode]
    paths = [config(arm, signed_rows[arm]["release"]) for arm in enroll]
    folder.mkdir(parents=True)
    catalog = folder / "models.json"
    catalog.write_text(json.dumps(paths, indent=2))
    service = studio.Studio(
        studio.catalogue(catalog), studio.library.VisualInput(index=studio.library.INDEX)
    )
    by_arm = {}
    previous = None
    with torch.inference_mode():
        for arm, key in zip(enroll, service.options, strict=True):
            info, previous = replay(key, service, arm, signed_rows[arm]["release"], previous, folder)
            by_arm[arm] = info
            print(arm, len(info["results"]), info["through"], info["supplied"], flush=True)
    cost = src.receipt(cg, timer)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    write(
        doc,
        dict(
            mode=mode,
            release=pin,
            registration=PROTOCOL,
            question=sha256(QUESTION.encode()).hexdigest(),
            replacement=PHOTO,
            code={f: sha(f) for f in CODE},
            checker=sha(__file__),
            private={f.name: sha(f) for f in sorted(folder.glob("*.json"))},
            arms=by_arm,
            cost=cost,
        ),
    )
    print("terminal", sha(doc), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
