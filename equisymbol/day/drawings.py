"""The optional two-volume reader. No file paths or page numbers come from the client."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import json

from PIL import Image

from ..immediate import field, encode
from ..page_packets import Carrier, lexicon, digest, value
from .desk import BadInput, check

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / ".local/stream-v1/book-history/index.json.gz"
CHOICES = ("evolution-2", "evolution-supplement")
# Only the independently checked decision may enable this feature.
DECISION = {
    "check": "6aa91d25f3feb24f826c71f596087679919e8c558e6de5d4585ff30639265401",
    "prior": "51b9f980aba886530fd1d6353cf4e6afbc8aa31437970e03ea877589e4f8ea97",
    "arm": "single",
    "weights": "0a040556d811323bdeaae5b961625fa1bbd2849b48a94a58bd76b0aa99800911",
    "fit": "f5d0bbf73b5cfe6d4a8c647bf904269640a8048cc7b415042e3a1d5528ff4fc7",
}


def registered():
    if DECISION is None or not INDEX.is_file():
        return {}
    return {
        "history": dict(
            pin=DECISION["weights"],
            previous=False,
            title="Chinese · Character history",
            title_zh="中文 · 汉字字形演变",
            purpose="Ask about one character. These are the book’s drawings, in printed order. Verify them against the page.",
            purpose_zh="一次请问一个字。返回书中按原顺序排列的字形，请对照原页核实。",
        )
    }


def restore():
    from ..document_eye import book_plates as plates, history_release as old

    if DECISION is None:
        raise ValueError("No installed decision")
    from ..document_eye import history

    path = ROOT / "evidence/stream-v1/glyph-fixation"

    def record(stage, key):
        src = path / (stage + ".json")
        return json.loads(plates._bytes(src, key))

    checked = record("verification", DECISION["check"])
    result = record("result", checked["result"])
    arm = DECISION["arm"]
    if (
        not checked["verified"]
        or checked["decision"] != result["decision"]
        or checked["decision"]["selected"] != arm
    ):
        raise ValueError("Pointer differs from signed decision")
    if old.PREVIEW or old.RECOUNT != DECISION["prior"]:
        raise ValueError("Unexpected reference reader")
    desk = plates.Desk.load(old.RECOUNT)
    if desk.decision["model"] != "single":
        raise ValueError("Unexpected reference pointer")
    expected = DECISION["weights"]
    if arm == "single":
        _, _, _, prior = plates.plan(old.RECOUNT)
        if prior["models"]["single"]["state"] != expected:
            raise ValueError("Reference pointer differs")
        return desk
    if arm not in ("fixed", "marginal"):
        raise ValueError("Invalid pointer")
    trained = record("fit", DECISION["fit"])
    item = trained["models"][arm]
    if item["state"] != expected:
        raise ValueError("Pointer differs from registered fit")
    model = history.Focus.load(ROOT / item["path"], expected)
    desk.reader = history.Pointer(model, desk.reader.alphabet)
    desk.decision = dict(model=arm, review=DECISION["check"], preview=False)
    return desk


def oriented_boxes(rectangles, size, turns):
    """The exact inverse of unturn for a whole source page."""
    w, h = size
    if turns not in (0, 1, 2, 3):
        raise ValueError("Unknown page orientation")
    boxes = []
    for rect in rectangles:
        x, y, a, b = map(int, rect)
        if not (0 <= x < a <= w and 0 <= y < b <= h):
            raise ValueError("Unknown source address")
        width = w
        height = h
        for _ in range(turns):
            x, y, a, b = y, width - a, b, width - x
            width, height = height, width
        boxes.append([x, y, a, b])
    return boxes


def to_reader(ledger, public):
    from radial.stream_routing import orient

    rec = ledger.record
    files = ledger.files
    if rec["selection"]["status"] != "ready":
        raise BadInput("uncertain")
    for filename in ("history.eqg", "history.png", "original.png", "question.png"):
        if digest(files[filename]) != rec["sha256"][filename]:
            raise ArithmeticError("Inconsistent book receipt")
    cells = Carrier.receive(lexicon(), files["history.eqg"])
    entries = rec["source"]["items"]
    if (
        cells.corrections
        or not entries
        or cells.ink.fingerprint != rec["source"]["key"]
        or [c.digest for c in cells.ink.cells] != [s["sha"] for s in entries]
    ):
        raise ArithmeticError("The drawing sequence changed")
    answer = public.add("answer", cells.ink)
    if (
        answer["packet"] != rec["sha256"]["history.eqg"]
        or answer["png"] != rec["sha256"]["history.png"]
        or rec["boxes"] != answer["boxes"]
    ):
        raise ArithmeticError("Changed rendering")
    turns = rec["source"]["turns"]
    atlas = [s["box"] for s in entries]
    with Image.open(BytesIO(files["original.png"])) as im:
        boxes = oriented_boxes(atlas, im.size, turns)
        reference = orient(im, turns)
        src = SimpleNamespace(original=reference, region=lambda i, j: boxes[i:j])
        page = public.add("page", cells.ink, field=src)
        if page["packet"] != answer["packet"]:
            raise ArithmeticError("Original drawings and strip differ")
    question = files["question.png"]
    pin = digest(question)
    public.blobs[pin] = encode(question)
    cite = rec["citation"]
    return dict(
        edition=cite["id"],
        volume=cite["name"],
        number=int(cite["number"]),
        count=int(cite["count"]),
        pdf=cite["original"],
        image=rec["sha256"]["original.png"],
        turns=turns,
        raw_boxes=atlas,
        prompt=pin,
        focus=rec["request"]["nominated"],
    )


def history_answer(cache, row, pulse, cancel):
    from .workbook import Record

    if (
        set(row) != {"mode", "reader", "page", "question", "previous"}
        or row["mode"] != "lens"
        or row["previous"] is not None
        or row["page"] not in (None, *CHOICES)
    ):
        raise BadInput("request")
    started = perf_counter()
    channel, q = value(field(row["question"]), 160)
    if channel == "tokens" and len(q.text) > 160:
        raise BadInput("question")
    if cache.key != "history" and pulse:
        pulse("restore")
    try:
        cold = cache.load("history")
    except (OSError, ValueError):
        raise BadInput("books") from None
    ready = perf_counter()
    check(cancel)
    if pulse:
        pulse("read")
    target = cache.engine(q, row["page"])
    check(cancel)
    status = target.record["selection"]["status"]
    if status != "ready":
        raise BadInput(
            status
            if status in ("unclear_question", "no_column", "ambiguous")
            else "uncertain"
        )
    public = Record()
    book = to_reader(target, public)
    check(cancel)
    now = perf_counter()
    return dict(
        native=True,
        reader="history",
        release=DECISION["weights"],
        book=book,
        input="volume",
        question_input=channel,
        offered_previous=False,
        used_previous=False,
        restore_s=ready - started if cold else 0.0,
        warm_s=now - ready,
        seconds=now - started,
        strips=public.strips,
        blobs=public.blobs,
        action="drawings",
        locations=[
            dict(start=0, stop=len(book["raw_boxes"]), kind="quote", operand=None)
        ],
        changed=[],
        windows=1,
    )
