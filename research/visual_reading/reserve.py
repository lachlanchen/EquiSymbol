"""Reserve a second set of documents. No model weights or predictions enter selection."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter

from fontTools.ttLib import TTFont
from PIL import Image, ImageFont

from research.answer_transfer import sources as first
from research.answer_transfer.printer import Typesetter, SIZE
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha


PUBLIC = Path("evidence/stream-v1/visual-reading/")
PRIVATE = Path(".local/stream-v1/visual-reading/")
OUT = PUBLIC / "sources.json"
X = PRIVATE / "sources.json"
Y = PRIVATE / "targets.json"
RULE = "a2ef0faec5515ef2b0b9c28e5c0a21e71fcf780684ec8d88ec02c55231fb942c"
PREVIOUS = "1a8558fffb418785b6c769b00dcc67b6bc6136e33539dc83d6348161017486bd"
LIMIT = 128
RUN = 47
NAMES = first.COLLECTIONS
VIEWS = ("clean", "jpeg")
FONTS = {
    "en": (
        "truetype/liberation/LiberationSans-Regular.ttf",
        0,
        "4659bc0c58c5028dd488ec928d41d9265db43d9b669fc14ca8b0832daca7b144",
    ),
    "zh": (
        "opentype/noto/NotoSansCJK-Regular.ttc",
        2,
        "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    ),
}
norm = first.old.norm


class Print(Typesetter):
    def __init__(self, language):
        self.language = language
        face, idx, expected = FONTS[language]
        self.path = Path("/usr/share/fonts") / face
        if sha(self.path) != expected:
            raise ValueError("Unexpected font")
        with TTFont(self.path, fontNumber=idx) as font:
            self.codes = set(font.getBestCmap().keys())
        self.font = ImageFont.truetype(str(self.path), SIZE, index=idx)


def encode(im, view):
    if im.mode != "L" or min(im.size) < 2:
        raise ValueError("Need the original grayscale print")
    buf = BytesIO()
    if view == "clean":
        im.save(buf, format="PNG")
    elif view == "jpeg":
        small = im.resize(tuple(n * 2 // 3 for n in im.size), Image.Resampling.LANCZOS)
        low = small.resize(im.size, Image.Resampling.BICUBIC)
        low.save(buf, format="JPEG", quality=60, optimize=False, progressive=False)
    else:
        raise ValueError("Unknown view")
    return buf.getvalue()


def uid(key, passage):
    return sha256("\0".join(("reading-from-print-v2", key, passage)).encode()).hexdigest()


class History:
    """Complete 47-character windows. Shorter candidates get exact substring checks."""

    def __init__(self, blocked=()):
        self.documents = set()
        self.questions = set(blocked)
        self.passages = []
        self.windows = set()

    def overlaps(self, passage):
        p = norm(passage)
        if len(p) < RUN:
            return not p or any(p in text for text in self.passages)
        return any(p[i : i + RUN] in self.windows for i in range(len(p) - RUN + 1))

    def remember(self, doc, passage, questions):
        self.documents.add(norm(doc))
        self.questions.update(map(norm, questions))
        p = norm(passage)
        self.passages.append(p)
        self.windows.update(p[i : i + RUN] for i in range(len(p) - RUN + 1))


def select(previous):
    raw = [(key, d, p, qa) for key in NAMES for d, p, qa in first.records(key)]
    overlaps, blocked, census = first.overlap(raw)
    scheduled = {x["id"]: x for x in previous}
    assert len(previous) == len(scheduled) == 256
    history = History(blocked)
    found = set()
    for k, d, p, qs in raw:
        key = first.uid(k, p)
        if key in scheduled:
            row = scheduled[key]
            assert (
                row["passage"] == p
                and k == row["key"]
                and all(any(q["question"] == s for q in qs) for s in row["questions"])
            )
            # Include every original document sharing that selected paragraph.
            history.remember(d, p, row["questions"])
            found.add(key)
    assert found == scheduled.keys()
    fonts = {k: Print(k) for k in FONTS}
    eligible = {k: [] for k in NAMES}
    counts = {k: Counter() for k in NAMES}
    for j, (k, d, p, qs) in enumerate(raw):
        c = counts[k]
        c["source"] += 1
        if j in overlaps:
            c["old_history"] += 1
        elif norm(d) in history.documents:
            c["first_document"] += 1
        elif history.overlaps(p):
            c["first_passage_run"] += 1
        elif not fonts[k[:2]].supports(p):
            c["unsupported"] += 1
        else:
            eligible[k].append((uid(k, p), d, p, qs))
    inputs = []
    targets = []
    for k, rows in eligible.items():
        c = counts[k]
        c["candidates"] = len(rows)
        for key, d, p, qs in sorted(rows, key=lambda t: t[0]):
            c["visited"] += 1
            if norm(d) in history.documents or history.overlaps(p):
                c["selected_overlap"] += 1
                continue
            chosen = first.choose(p, qs, fonts[k[:2]], history.questions, c)
            if not chosen:
                c["unpaired"] += 1
                continue
            questions, spans = chosen
            texts = [q["question"] for q in questions]
            assert all(norm(s) not in history.questions for s in texts)
            inputs.append(dict(key=k, id=key, passage=p, questions=texts))
            targets.append(dict(key=k, id=key, ids=[q["id"] for q in questions], targets=spans))
            history.remember(d, p, texts)
            c["enrolled"] += 1
            if c["enrolled"] == LIMIT:
                break
    return inputs, targets, counts, census


def verify(x):
    assert len({norm(s) for r in x for s in r["questions"]}) == len(x) * 2
    assert len(set(r["id"] for r in x)) == len(x)
    for r in x:
        assert set(r) == {"key", "id", "passage", "questions"}
        assert r["key"] in NAMES and r["id"] == uid(r["key"], r["passage"])
        assert all(1 <= len(q) and len(r["passage"]) + len(q) <= 960 for q in r["questions"])
    for name in NAMES:
        rows = [r["id"] for r in x if r["key"] == name]
        assert len(rows) <= LIMIT and sorted(rows) == rows


def binding():
    if not __debug__ or sha(PUBLIC / "protocol.md") != RULE or sha(first.OUT) != PREVIOUS:
        raise ValueError("Require signed plans and original cohort")
    return dict(
        protocol=RULE,
        previous=PREVIOUS,
        earlier=first.bindings(),
        implementation=sha(__file__),
        fonts={k: list(v) for k, v in FONTS.items()},
        run=RUN,
    )


def inputs(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require external source seal")
    plan = read(OUT)
    assert plan["bindings"] == binding() and sha(X) == plan["inputs"]
    x = read(X)
    assert len(x) == plan["passages"]
    verify(x)
    return x


def main(rule):
    t = perf_counter()
    root = cpu()
    if rule != RULE or any(p.exists() for p in (OUT, X, Y)):
        raise ValueError("Need a signed new reservation")
    b = binding()
    first.originals()
    old = first.inputs(PREVIOUS)
    x, y, counts, prior = select(old)
    assert first.inputs_are_closed(x, y)
    verify(x)
    for key in NAMES:
        assert counts[key]["enrolled"] == sum(r["key"] == key for r in x)
    assert {norm(q) for r in x for q in r["questions"]}.isdisjoint(
        norm(q) for r in old for q in r["questions"]
    )
    write(X, x)
    write(Y, y)
    write(
        OUT,
        dict(
            bindings=b,
            counts=counts,
            prior=prior,
            passages=len(x),
            questions=len(x) * 2,
            qualified=all(counts[k]["enrolled"] >= 64 for k in NAMES),
            inputs=sha(X),
            targets=sha(Y),
            cost=receipt(root, t),
        ),
    )
    print({k: v["enrolled"] for k, v in counts.items()}, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
