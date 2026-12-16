"""Replay the optional decision on original whole images, typed queries and byte pieces."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import torch

from equisymbol import Pieces
from equisymbol.automatic import Automatic
from equisymbol.decide import Choice, observe, pixels
from equisymbol.desk import CORRECTION
from equisymbol.library import Dictionary, HERE, DATABASE, TILES, POINTER
from equisymbol.pipeline import Pipeline
from equisymbol.relations import DEFAULT
from equisymbol.vision import VisualInput, PREDICT
from radial.ilm.redraw import FOLDER, WEIGHTS, PAPER
from research.glyph_law import inputs
from research.line_eye import sources
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research import stream_written_cases as cases
from . import corpus as c, emit, score, recount, fit

INDEX = (
    Path("models/glyph-stream/lines/press-f32.safetensors"),
    "8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854",
)
PROTOCOL = "1251440f60ee80a23848bd8cdcc74cf25ff2ad8e230752c6254645f306b7b50d"
ORIGINAL = "35e59cf2d63be176fd0350e9b76d4283bd9f2e69b2c2ee442c3b430c5e192e65"
COLLECTION = Path(".local/stream-v1/ilm/collection")
LEDGER = c.LOCAL / "screens.jsonl.gz"
REPLIES = c.LOCAL / "production.jsonl.gz"
TARGET = c.PUBLIC / "serve.json"


def check(pin):
    if not __debug__ or sha(recount.TARGET) != pin:
        raise ValueError("Supply the separate audit digest")
    a = read(recount.TARGET)
    r = read(score.RESULT)
    assert (
        sha(score.RESULT) == a["result"]
        and a["code"] == sha(recount.__file__)
        and sha(score.__file__) == r["code"]
    )
    frame, rows = emit.frozen(r["freeze"])
    assert sha(c.PUBLIC / "serving.md") == PROTOCOL and sha(sources.PUBLIC / "result.json") == ORIGINAL
    assert sha(c.EVIDENCE / "glyph-dialogue/panel.json") == c.PANEL
    assert sha(score.REFINEMENT / "result.json") == score.HISTORICAL
    return frame["bindings"]["weights"], {(r["task"], r["uid"]): r for r in rows}


def costs(pin):
    paths = [
        (HERE / "subject.safetensors", POINTER),
        INDEX,
        DEFAULT,
        PREDICT,
        CORRECTION,
        (FOLDER / "writer.safetensors", WEIGHTS),
        (FOLDER / "projection.safetensors", PAPER),
        (fit.WEIGHTS, pin),
        (COLLECTION / "fit.db", DATABASE),
        (COLLECTION / "fit.bits", TILES),
    ]
    rows = {}
    for f, h in paths:
        assert sha(f) == h
        rows[f.name] = dict(sha=h, bytes=f.stat().st_size)
    return dict(
        selected_assets=rows,
        together=sum(rows[p.name]["bytes"] for p, _ in paths[:-2]),
        reading_room=sum(rows[p.name]["bytes"] for p, _ in paths[-2:]),
        code={
            f: sha(f)
            for f in (
                "research/glyph_law/consult/serve.py",
                "equisymbol/automatic.py",
                "equisymbol/vision.py",
                "equisymbol/pipeline.py",
                "equisymbol/lines.py",
                "equisymbol/registry.py",
                "equisymbol/desk.py",
                "equisymbol/edition.py",
                "equisymbol/library.py",
                "radial/ilm/library.py",
                "radial/ilm/redraw.py",
            )
        },
    )


@torch.inference_mode()
def separate(auto, q):
    gate = auto.gate
    q = q.strip_labels()
    if len(q) > 256:
        return Choice(None, None)
    state = observe(gate.reader, *pixels([q], gate.reader.device))
    v = float((state.summaries()[0] * gate.weights[:-1]).sum() + gate.weights[-1])
    return Choice(v, auto.pipeline._selector.select(q) if v > 0 else None)


def compare(auto, bench):
    t = []
    for i in range(6):
        row = {}
        modes = dict(shared=auto.gate.decide, separate=lambda q: separate(auto, q))
        for method in list(modes)[:: 1 if i % 2 else -1]:
            f = modes[method]
            start = perf_counter()
            records = [f(q) for q, x in bench]
            row[method] = perf_counter() - start
            assert [z.record() for z in records] == [x for _, x in bench]
        if i:
            t.append(row)
    return dict(
        questions=len(bench),
        positives=sum(a["request"] is not None for _, a in bench),
        passes=t,
        median={k: median(z[k] for z in t) for k in ("shared", "separate")},
    )


def screens(auto, source, examples, bench):
    gold = read(c.EVIDENCE / "glyph-dialogue/panel.json")["panel"]
    _, _, sheets = cases.books.projections(cases.transfer.SHEETS)
    pages = {r["example"]: r["article"] for r in sheets if r["layout"] == "intact"}
    groups = Counter()
    for blob, face, hx, png in sources.old.sources(sources.HISTORY):
        j = blob["example"]
        lang = ("en", "zh")[j % 4 // 2]
        key = lang + "_" + face
        groups[key] += 1
        if groups[key] <= 2:
            examples.append((key, png, j))
        t = perf_counter()
        try:
            scene = auto.pipeline.prepare(png)
        except ValueError as exc:
            yield dict(
                uid=j,
                group=key,
                source=hx,
                status="invalid",
                reason=type(exc).__name__,
                seconds=perf_counter() - t,
            )
            continue
        if not len(scene.working.visual):
            yield dict(uid=j, group=key, source=hx, status="empty", seconds=perf_counter() - t)
            continue
        answer = auto.route(scene)
        elapsed = perf_counter() - t
        q = scene.working.visual
        visit = auto.pipeline._selector.visit(q) if len(q) <= 256 else None
        a = visit.entry if visit else None
        same = a is not None and gold[j // 4]["record"] == a.identity
        if same:
            assert a.page == source.recall(pages[j])
        if answer.visit:
            assert answer.visit.reference.record() == visit.reference.record()
            assert answer.visit.entry == a
        if groups[key] <= 8:
            assert auto.route(q).record() == answer.record()
            bench.append((q, answer.choice.record()))
        yield dict(
            uid=j,
            group=key,
            source=hx,
            status=answer.status,
            seconds=elapsed,
            choice=answer.record(),
            working=q.fingerprint,
            camera=scene.original.fingerprint,
            width=len(q),
            requested=answer.visit is not None,
            found=answer.status == "located",
            correct=bool(answer.visit and same),
            possible=same,
            ungated=a.identity if a else None,
        )
        if sum(groups.values()) % 256 == 0:
            print("pages", sum(groups.values()), flush=True)
    assert len(groups) == 4 and set(groups.values()) == {512}


def report(items):
    rows = {}
    for k in ["all"] + sorted({r["group"] for r in items}):
        g = [r for r in items if k == "all" or r["group"] == k]
        rows[k] = dict(
            cases=len(g),
            statuses=Counter(r["status"] for r in g),
            total=sum(r["seconds"] for r in g),
            median=median(r["seconds"] for r in g),
            **{
                a: sum(int(r.get(a, False)) for r in g)
                for a in ("requested", "found", "correct", "possible")
            },
        )
    return rows


def typed():
    _, asks, _ = cases.books.projections(cases.transfer.SHEETS)
    for j in range(4):
        yield "search", str(j), asks[j]["question"]
    for r in emit.original.roster("translations")["translations"][:2]:
        yield "translations", r["id"], r["prompt"]
    for tag in ("numbers", "mgsm"):
        for r in [u for u in cases.exam_rows() if u["task"] == tag][:2]:
            yield tag, str(r["id"]), r["text"]


def describe(response):
    sig = json.dumps(
        [x.record() for x in response.citations],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    return dict(
        answer=response.visual.fingerprint,
        n=len(response.visual.cells),
        stop=response.reply.stop,
        citations=sha256(sig).hexdigest(),
        changed=sum(x.changed for x in response.citations),
    )


def call(auto, query):
    start = perf_counter()
    r, v = auto.answer(query, pictures_only=True)
    elapsed = perf_counter() - start
    if r.status == "located":
        b = auto.pipeline.consult(r.question, pictures_only=True)
        assert b.visit.query.visit.reference.record() == r.choice.request.record()
    else:
        b = auto.pipeline.write(r.question, pictures_only=True)
    output = describe(v)
    assert output == describe(b)
    assert v.visual == b.visual
    info = dict(route=r.record(), reply=output)
    return info, elapsed


def generation(auto, examples, old):
    p = score.REFINEMENT
    h = read(p / "result.json")
    prev = {
        r["uid"]: r for r in load_rows(p / "grades.jsonl.gz", h["grades"]) if r["split"] == "previous"
    }
    for group, uid, text in typed():
        r, t = call(auto, text)
        a = old[group, uid]
        assert r["route"]["question"] == a["surface"]
        assert r["route"]["score"] == (None if a["scores"] is None else a["scores"]["context"])
        raw = text.encode("utf-8")
        v, u = call(auto, Pieces.external([raw[i : i + 1] for i in range(len(raw))]))
        assert v == r
        historic = None
        if group == "search" and r["route"]["status"] == "located":
            former = prev[int(uid)]
            historic = dict(
                ink=r["reply"]["answer"] == former["hash"]["full"],
                stop=r["reply"]["stop"] == former["stop"]["full"],
            )
        yield dict(group=group, uid=uid, kind="typed", seconds=t, pieces=u, prior=historic, **r)
    for key, png, j in examples:
        r, t = call(auto, png)
        yield dict(group=key, uid=j, kind="page", seconds=t, png=sha256(png).hexdigest(), **r)


def main(pin):
    start = perf_counter()
    cap = inputs.bounds(8, False)
    for f in (TARGET, LEDGER, REPLIES):
        if f.exists():
            raise FileExistsError(f)
    w, old = check(pin)
    data = costs(w)
    examples = []
    bench = []
    source = cases.Sources()
    begin = perf_counter()
    with Dictionary(COLLECTION) as db:
        pipe = Pipeline(layer=VisualInput(index=INDEX), writer=FOLDER, pages=db)
        auto = Automatic(pipe, fit.WEIGHTS, w)
        assert auto.gate.reader is pipe._selector.pointer
        opened = perf_counter() - begin
        views = list(screens(auto, source, examples, bench))
        assert len(views) == 2048 and len(examples) == 8
        frames = save_rows(LEDGER, views)
        performance = compare(auto, bench)
        messages = list(generation(auto, examples, old))
        assert len(messages) == 18
        replies = save_rows(REPLIES, messages)
    usage = inputs.receipt(cap, start)
    assert usage["seconds"] < 5400 and not usage["swap_bytes"]
    write(
        TARGET,
        dict(
            audit=pin,
            assets=data,
            setup=opened,
            protocol=PROTOCOL,
            pages=sources.HISTORY,
            earlier=ORIGINAL,
            logs=frames,
            screens=report(views),
            warm=performance,
            answers=replies,
            calls=[
                dict(
                    kind=x["kind"],
                    group=x["group"],
                    status=x["route"]["status"],
                    elapsed=x["seconds"],
                    pieces=x.get("pieces"),
                    prior=x.get("prior"),
                    positions=x["reply"]["n"],
                    stop=x["reply"]["stop"],
                )
                for x in messages
            ],
            usage=usage,
        ),
    )
    print("terminal", sha(TARGET), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
