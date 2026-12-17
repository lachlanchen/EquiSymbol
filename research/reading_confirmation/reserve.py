"""Reserve untouched passages and print pairs independently of any model output."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

from fontTools.ttLib import TTFont
from PIL import ImageFont

from research.answer_transfer import sources as first
from research.answer_transfer.printer import Typesetter, SIZE
from research.visual_reading import reserve as old
from research.reading_transfer import corpus, overlap
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/reading-confirmation/")
PRIVATE = Path(".local/stream-v1/reading-confirmation/")
OUT, X, Y = PUBLIC / "sources.json", PRIVATE / "sources.json", PRIVATE / "targets.json"
RULE = "692bd61e77f745eae1f0acebca259eb80839c6a4383b9e6afa71b919def7c43c"
PREVIOUS = "7bf937095d6f9520817ce55997aa9a28ed3a8b2a5a2dfd135cd623a4eacf3a16"
POPULATION = "1ac3ae22ad649dc1b48c40fc0f579afaaf1713558b45fdb106062a65ecb3d761"
LIMIT, KEEP, MIN = 72, 64, 48
VIEWS = ("sans", "serif")
NAMES, norm = old.NAMES, old.norm
FONTS = {
    "en": (
        "truetype/dejavu/DejaVuSerif.ttf",
        0,
        "8f2c103bfa3fd5de71f1b92b18f21906b5a26871fb7e19a9a4c9af539c3cc7ab",
    ),
    "zh": (
        "opentype/noto/NotoSerifCJK-Medium.ttc",
        2,
        "9a9bec9cdcbb187384748656fa8e63f3c29b30c84e20fb91ec0af944e2bc2a29",
    ),
}


class Print(Typesetter):
    def __init__(self, language):
        self.language = language
        name, idx, expected = FONTS[language]
        self.path = Path("/usr/share/fonts") / name
        if sha(self.path) != expected:
            raise ValueError("Wrong second typeface")
        with TTFont(self.path, fontNumber=idx) as font:
            self.codes = set(font.getBestCmap().keys())
        self.font = ImageFont.truetype(str(self.path), SIZE, index=idx)


def printer(k, view):
    if view not in VIEWS:
        raise ValueError("Unknown view")
    return (Print if view == "serif" else old.Print)(k[:2])


class Both:
    def __init__(self, k):
        self.faces = [printer(k, v) for v in VIEWS]

    def supports(self, s):
        return all(p.supports(s) for p in self.faces)


def uid(key, passage):
    return sha256("\0".join(("visual-confirmation-v1", key, passage)).encode()).hexdigest()


def course(passages, training, chunk=20000):
    """Index overlapping windows in bounded slabs. Never merge unrelated strings."""
    possible = {i: norm(p) for i, p in enumerate(passages)}
    questions = set()
    excluded = set()
    slab = set()

    def scan():
        runs = overlap.Runs(sorted(slab))
        excluded.update(i for i, p in possible.items() if runs.hit(p))
        slab.clear()

    for r in training:
        questions.add(norm(r["question"]))
        slab.add(norm(r["passage"]))
        if len(slab) >= chunk:
            scan()
    if slab:
        scan()
    return questions, excluded


def remember(history, raw, cohort, identify):
    lookup = {s["id"]: s for s in cohort}
    assert len(lookup) == len(cohort)
    found = set()
    for k, d, p, qs in raw:
        u = identify(k, p)
        if u in lookup:
            s = lookup[u]
            assert (
                p == s["passage"]
                and s["key"] == k
                and set(s["questions"]) <= set(q["question"] for q in qs)
            )
            history.remember(d, p, s["questions"])
            found.add(u)
    assert found == lookup.keys()


def select():
    raw = [(k, d, p, qa) for k in NAMES for d, p, qa in first.records(k)]
    overlaps, blocked, census = first.overlap(raw)
    earlier = [(first.inputs(old.PREVIOUS), first.uid), (old.inputs(PREVIOUS), old.uid)]
    print("earlier", len(overlaps), flush=True)
    meta = corpus.verified(POPULATION)
    rejected, hits = course(
        [p for k, d, p, qs in raw], load_rows(corpus.ROWS, meta["private"][corpus.ROWS.name])
    )
    print("course", len(rejected), len(hits), flush=True)
    history = old.History(blocked)
    history.questions.update(rejected)
    for cohort, identify in earlier:
        remember(history, raw, cohort, identify)
    fonts = {k: Both(k) for k in FONTS}
    eligible = {k: [] for k in NAMES}
    counts = {k: Counter() for k in NAMES}
    for j, (k, d, p, qs) in enumerate(raw):
        c = counts[k]
        c["source"] += 1
        if j in overlaps:
            c["earlier"] += 1
        elif norm(d) in history.documents:
            c["prior_document"] += 1
        elif len(norm(p)) < old.RUN:
            c["short"] += 1
        elif history.overlaps(p):
            c["prior_run"] += 1
        elif j in hits:
            c["training_run"] += 1
        elif not fonts[k[:2]].supports(p):
            c["unsupported"] += 1
        else:
            eligible[k].append((uid(k, p), d, p, qs))
    x, y = [], []
    for k, rows in eligible.items():
        c = counts[k]
        c["eligible"] = len(rows)
        for u, d, p, qs in sorted(rows, key=lambda row: row[0]):
            c["visited"] += 1
            if norm(d) in history.documents or history.overlaps(p):
                c["overlap"] += 1
                continue
            choice = first.choose(p, qs, fonts[k[:2]], history.questions, c)
            if not choice:
                c["unpaired"] += 1
                continue
            questions, spans = choice
            texts = [q["question"] for q in questions]
            assert all(norm(q) not in history.questions for q in texts)
            x.append(dict(key=k, id=u, passage=p, questions=texts))
            y.append(dict(key=k, id=u, ids=[q["id"] for q in questions], targets=spans))
            history.remember(d, p, texts)
            c["enrolled"] += 1
            if c["enrolled"] == LIMIT:
                break
    return (
        x,
        y,
        counts,
        dict(
            census=census,
            earlier_printed=[len(r) for r, _ in earlier],
            training_questions=len(rejected),
            training_hits=len(hits),
        ),
    )


def verify(x):
    assert len({norm(q) for d in x for q in d["questions"]}) == len(x) * 2
    assert len({d["id"] for d in x}) == len(x)
    assert all(
        set(d) == {"id", "key", "passage", "questions"}
        and d["key"] in NAMES
        and d["id"] == uid(d["key"], d["passage"])
        and len(d["questions"]) == 2
        for d in x
    )
    assert [d["id"] for d in x] == [
        u for k in NAMES for u in sorted(d["id"] for d in x if d["key"] == k)[:LIMIT]
    ]
    assert all(len(d["passage"]) + len(q) <= 960 for d in x for q in d["questions"])


def binding():
    if (
        not __debug__
        or sha(PUBLIC / "protocol.md") != RULE
        or sha(old.OUT) != PREVIOUS
        or sha(corpus.OUT) != POPULATION
    ):
        raise ValueError("Bad external pins")
    return dict(
        rule=RULE,
        previous=PREVIOUS,
        training=POPULATION,
        earlier=old.binding(),
        code={
            str(Path(p).resolve().relative_to(Path.cwd())): sha(p)
            for p in [__file__, corpus.__file__, overlap.__file__, str(overlap.SOURCE)]
        },
        faces={k: list(v) for k, v in FONTS.items()},
    )


def inputs(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Bad source pin")
    r = read(OUT)
    assert r["bindings"] == binding() and r["inputs"] == sha(X)
    x = read(X)
    verify(x)
    return x


def main(rule):
    t = perf_counter()
    root = cpu()
    if rule != RULE or any(p.exists() for p in (OUT, X, Y)):
        raise ValueError("Require signed new selection")
    first.originals()
    b = binding()
    x, y, counts, prior = select()
    assert first.inputs_are_closed(x, y)
    verify(x)
    write(X, x)
    write(Y, y)
    write(
        OUT,
        dict(
            bindings=b,
            counts=counts,
            prior=prior,
            passages=len(x),
            questions=2 * len(x),
            inputs=sha(X),
            targets=sha(Y),
            addresses=[r["id"] for r in x],
            cost=receipt(root, t),
        ),
    )
    print({k: c["enrolled"] for k, c in counts.items()}, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
