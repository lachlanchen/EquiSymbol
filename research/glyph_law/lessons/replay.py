"""Check a real, private, restartable correction course on the registered training material."""

from radial import stream_written_page as native
from research.emit_stream_inline import receipt
from hashlib import sha256
import json
import gzip
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path

import torch
from equisymbol.lessons import Lesson, print_answer, quote_answer, concatenate
from equisymbol.tune import Workshop, _identity
from equisymbol.writer import load
from radial.stream_folio import Folio
from radial import stream_written_log as record
from research.glyph_law import emit as parent
from research.glyph_law.quotation import data as d, prepare
from research.glyph_law.lessons.labels import derive
from research.stream_legend import read, sha, write

PROTOCOL = "c3f1a629f5b132671c16a3500907687ac5c1a17c1f424dd65c3ef97c2026646d"
PREPARATION = "00c786d1839e7765330941c3fbd20b02cde14f122a96c9563fd789be6a789811"
FIT = "ed3c2ff3d74d79f7c1ca8f5e99b514ad7b0921dd761453efe66e6eb9b808369f"
PUBLIC = parent.src.PUBLIC / "lessons"
ROOT = parent.src.LOCAL / "lessons"


def selected():
    prepare.validate(PREPARATION)
    book = prepare.Pool()
    seen = {}
    with gzip.open(d.PRIVATE, "rb") as fd:
        for raw in fd:
            x = d.Lesson(**json.loads(raw))
            if x.layout != "repeat" and x.language not in seen:
                assert len(x.questions) == 2
                seen[x.language] = (x, sha256(raw).hexdigest())
    assert len(seen) == 2

    def paper(seq):
        return Folio(tuple(book.glyph(k) for k in seq))

    plan = []
    for language, (lesson, digest) in seen.items():
        (text, answers), (swapped, plates), _ = list(lesson.views())
        q, r = map(paper, lesson.questions)
        p, t = paper(text), paper(swapped)
        a = lesson.text.index(lesson.answers[0])
        answer = quote_answer(p, a, a + len(lesson.answers[0]))
        b = swapped.index(plates[1][0])
        icon = quote_answer(t, b, b + 1)
        plan.append(("print", language, digest, Lesson.make(None, q, answer, source=p)))
        plan.append(("copy", language, digest, Lesson.make(None, r, icon, source=t)))
        for i, request in enumerate((q, r)):
            try:
                marks = print_answer(lesson.answers[i])
            except ValueError as err:
                if "No drawing for U+" not in str(err):
                    raise
                plan.append(("unsupported", language, digest, None))
            else:
                plan.append(("draw", language, digest, Lesson.make(None, request, marks, source=p)))
        y = Lesson.make(None, r, concatenate(icon, icon), source=t, start=1)
        plan.append(("intervention", language, digest, y))
    return plan


def digest(d):
    return sha256(json.dumps(d, ensure_ascii=True, sort_keys=True, allow_nan=False).encode()).hexdigest()


@torch.no_grad()
def measure(w, rows):
    items = []
    for kind, locale, raw, item in rows:
        res = dict(source=raw, task=kind, locale=locale, covered=item is not None)
        if item is not None:
            stats = w.objective([item])
            res.update(
                actions=stats.actions,
                marks=stats.marks,
                intervals=stats.intervals,
                origins=stats.occurrences,
                drawing_nats=stats.drawings.item(),
                location_nats=stats.copies.item(),
                verb_nats=stats.verbs.item(),
                nats=stats.nll.item(),
                directions=stats.forecasts,
            )
        items.append(res)
    return items


@torch.inference_mode()
def replies(model, course):
    records = []
    for item in course:
        history = item.answer
        parts = native.reenter(history.visual, history.boundaries)
        result = model.write(item.page, prefix=parts[: item.start], maximum=48)
        records.append(record.write(item.page, result))
    return records


def signatures(w):
    moments = {}
    for name, v in w.trainable.items():
        values = w.opt.state[v]
        for k, t in values.items():
            moments[f"{k}.{name}"] = sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
    assert sum(key.startswith("exp_avg_sq.") for key in moments) > 0
    return dict(
        student=_identity(w.writer.model),
        head=_identity(w.head),
        moments=digest(moments),
        states=len(moments),
    )


def main(tr, ret):
    started = perf_counter()
    cg = parent.src.bounds(8, False)
    path = PUBLIC / "result.json"
    if path.exists() or not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL:
        raise ValueError("Require an unused, registered replay")
    for key, pin in [("translations", tr), ("retention", ret)]:
        parent.check(key, pin)
    weights = parent.validated("shared", FIT)
    atlas = Path("models/glyph-stream/lessons/aliases.json")
    assert atlas.read_bytes() == derive()
    original = parent.src.LOCAL / "shared" / "writer.safetensors"
    pipe = load(original, weights)
    rows = selected()
    course = [v[-1] for v in rows if v[-1] is not None]
    assert len(course) >= 6 and len(rows) == 10
    ROOT.mkdir(parents=True, exist_ok=True)
    w = Workshop(pipe, scope="decoder", rate=0.0001, forecast=0.5, horizon=1)
    initial = measure(w, rows)

    with TemporaryDirectory(dir=ROOT) as tmp:
        first, second = Path(tmp) / "once", Path(tmp) / "twice"
        step1 = w.step(course)
        pin1 = w.save(first)
        after_one = signatures(w)
        step2 = w.step(course)
        target = signatures(w)
        endings = measure(w, rows)
        originals = replies(w.writer, course)
        print("direct", len(course), step1["nats"], step2["nats"], flush=True)
        del w

        resumed = Workshop.resume(pipe, first, pin1)
        assert signatures(resumed) == after_one and resumed.updates == 1
        assert resumed.step(course) == step2
        assert signatures(resumed) == target and measure(resumed, rows) == endings
        pin2 = resumed.save(second)
        manifest = read(second / "manifest.json")
        assert sha(second / "manifest.json") == pin2
        restored = load(second / "writer.safetensors", manifest["files"]["writer.safetensors"])
        assert _identity(restored.writer.writer.model) == target["student"]
        after = replies(restored.writer.writer, course)
        assert originals == after
        files = {p.name: p.stat().st_size for p in second.iterdir()}
    assert weights == sha(original)
    elapsed = receipt(cg, started)
    assert elapsed["seconds"] < 2700 and not elapsed["swap_bytes"]
    result = dict(
        registration=PROTOCOL,
        preparation=PREPARATION,
        fit=FIT,
        base=weights,
        translations=tr,
        retention=ret,
        bindings={
            str(p): sha(p)
            for p in (
                "research/glyph_law/lessons/replay.py",
                "research/glyph_law/lessons/labels.py",
                "equisymbol/lessons.py",
                "equisymbol/tune.py",
                "equisymbol/writer.py",
                "radial/ilm/checkpoint.py",
                "equisymbol/horizon.py",
                atlas,
            )
        },
        options=resumed.options,
        trainable=resumed.parameters,
        steps=[step1, step2],
        before=initial,
        after=endings,
        update_1=after_one,
        update_2=target,
        manifests=[pin1, pin2],
        sizes=files,
        replies=digest(after),
        stops=[row["stop"] for row in after],
        exact_replays=len(after),
        resources=elapsed,
    )
    write(path, result)
    print("terminal", sha(path), len(after), elapsed, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
