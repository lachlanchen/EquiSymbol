"""Answer without alternatives, then preserve the actual marks before the join."""

from __future__ import annotations

from collections import Counter
from itertools import groupby
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import torch

from equisymbol import sightline as app
from equisymbol.visual_dialogue import ink, layout
from radial.stream_folio import Folio, Glyph
from research.visual_dialogue import responses
from research.reading_field import fetch
from research.emit_stream_glance import serialize
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import write, sha
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_evidence import pictures
from research.visual_support.emit import legacy
from . import train
from .train import c, s


QWEN_VIEW = "full2560"
LIMIT = 96
PANELS = ("compact", "reader", "general")
POLICIES = ("always", *train.SCORES, "odds")
ORDERED = "separated"
PREFIX = {
    "en": "Read this page. Give only the shortest exact quotation that answers the question. If the page does not give the answer, output just ?\n",
    "zh": "请读这一页。只抄出能回答问题的最短原文。如果本页没有答案，请只输出一个半角问号 ?\n",
}
DIR = c.PRIVATE / "outputs"


def bindings(src, key):
    meta = train.release(key)
    assert meta["bindings"]["source"] == src
    return dict(
        source=src,
        calibration=key,
        old=c.previous.sources(),
        qwen=c.PIN(fetch.PATH, fetch.PIN),
        mode=QWEN_VIEW,
        cap=LIMIT,
        instructions=PREFIX,
        code=c.ENGINE(
            c.HERE / "emit.py",
            "research/visual_evidence/emit.py",
            "research/visual_evidence/pictures.py",
            "research/visual_dialogue/responses.py",
            "research/emit_stream_glance.py",
            "research/reading_field/fetch.py",
            "equisymbol/page_flow.py",
            "equisymbol/visual_moments.py",
            "equisymbol/uncertain_page.py",
            "equisymbol/alphabet_attention.py",
            "equisymbol/sightline.py",
            "equisymbol/visible_reply.py",
            *[
                "equisymbol/visual_dialogue/" + name + ".py"
                for name in (
                    "sightline",
                    "ink",
                    "prompt",
                    "surface",
                    "reading_field",
                    "foveal",
                    "perception",
                    "reading",
                    "layout",
                )
            ],
        ),
    )


def policy(scores, rules):
    if set(scores) != set(rules) or ORDERED not in scores:
        raise ValueError("Missing decision")
    accepts = {k: s.publish(v, rules[k]["threshold"]) for k, v in scores.items()}
    return dict(always=True, **accepts, odds=s.publish(scores[ORDERED], 0))


def panel(meta):
    return list(load_rows(c.PRIVATE / "panel.gz", meta["files"]["panel.gz"]))


def documents(bound, meta, only=None):
    # This iterator opens questions and original prints only.
    for kind, lang, v, p, raw, qs in legacy.source_stream(bound["old"]):
        if only is not None:
            if kind != "dev" or v != "clean" or lang != "en":
                continue
            qs = [r for r in qs if r["id"] in only]
            if not qs:
                continue
        yield kind, lang, v, p, raw, qs
    painter = c.Lines()
    rows = load_rows(c.PRIVATE / "transfer.gz", meta["files"]["transfer.gz"])
    for p, group in groupby(rows, key=lambda r: r["passage"]):
        items = [r for r in group if only is None or r["id"] in only]
        if items:
            raw = c.encode(painter.print(p)[0], "clean")
            h = pictures.rawsha(raw)
            assert all(r["pixels"] == h for r in items)
            yield "transfer", "zh", "clean", p, raw, items


def identity(kind, lang, v, p, image, r):
    return dict(
        kind=kind,
        language=lang,
        view=v,
        id=r["id"],
        family=r["group"],
        passage=pictures.rawsha(p.encode()),
        image=image,
        question=pictures.rawsha(r["question"].encode()),
    )


def entries(bound, meta, short):
    selected = panel(meta) if short else None
    only = {x["id"] for x in selected} if short else None
    ready = {}
    for kind, lang, v, p, raw, questions in documents(bound, meta, only):
        h = pictures.rawsha(raw)
        for r in questions:
            record = identity(kind, lang, v, p, h, r)
            block = record, raw, r["question"]
            if not short:
                yield block
            else:
                assert r["id"] not in ready
                ready[r["id"]] = block
    if short:
        for item in selected:
            row = ready.pop(item["id"])
            assert (
                row[0]["passage"] == item["page"]
                and row[0]["language"] == item["language"]
            )
            yield row
        assert not ready


def material(name):
    return DIR / (name + ".gz"), DIR / (name + ".zip")


def install(name, key, book, device):
    if name == "general":
        engine = app.build(device, *app.verify())
        assert engine.about["spatial"] is None
        return engine, engine.about
    if name == "reader":
        reader = s.Reader.load(
            train.MODELS / "calibration.json", key, device=device, capture=True
        )
        engine = reader.model
    else:
        engine = s.System.load(s.DEEP, s.READER, device=device, capture=False)
        heads = {
            arm: s.restore(train.MODELS / (arm + ".safetensors"), h, device)
            for arm, h in zip(c.ARMS, (book["control"], book["weights"]), strict=True)
        }
        engine.attention = s.SelectiveExecution(
            engine.reader, engine.attention.lexicon, heads, capture=True
        )
    return engine, dict(
        single=book["parameters"],
        extra_control=0 if name == "reader" else (book["parameters"] - train.BASE_SIZE),
        layouts=len(engine.attention.buffers),
        device=str(device),
    )


@torch.inference_mode()
def compact(engine, raw, q, rules):
    path = engine.attention
    path.latest = None
    try:
        view = engine.observe(q, raw)
    except (ArithmeticError, ValueError) as e:
        return dict(failure="camera/" + type(e).__name__, detected=None), None
    n = len(view.field)
    if view.head is None:
        return dict(failure="width", detected=n), None
    proposal = view.answer(path)
    scores = {k.replace("reader", ORDERED): v for k, v in path.take().items()}
    scores["confidence"] = proposal.probability
    cuts = {k: rules[k] for k in scores}
    spelling = proposal.spelling()
    pixels = dict(
        original=serialize(proposal.evidence), working=serialize(proposal.visual)
    )
    row = dict(
        failure=None,
        detected=n,
        left=proposal.left,
        right=proposal.right,
        boxes=proposal.boxes,
        spelling=spelling.text,
        holes=list(spelling.holes),
        scores=scores,
        decisions=policy(scores, cuts),
    )
    return row, pixels


def large(engine, raw, q, lang):
    request = PREFIX[lang] + q
    page = ink.photo(raw)
    source = layout.Page(Glyph.from_image(page), Folio(()), ())
    try:
        w = engine.read(
            request, page=source, mode=QWEN_VIEW, document=False, limit=LIMIT
        )
    except (ArithmeticError, ValueError) as e:
        return dict(failure="prompt/" + type(e).__name__, limit=LIMIT), None
    if not (
        w.turn.lexical
        and w.turn.result.request == request
        and w.limit == LIMIT
        and w.mode == QWEN_VIEW
        and len(w.grids) == 1
    ):
        raise ValueError("Wrong question path")
    return dict(failure=None, limit=LIMIT, grid=w.grids[0]), w


def timed(name, engine, raw, question, language, rules):
    torch.cuda.synchronize()
    start = perf_counter()
    if name == "general":
        r, output = large(engine, raw, question, language)
    else:
        r, output = compact(engine, raw, question, rules)
    torch.cuda.synchronize()
    r["elapsed"] = perf_counter() - start
    return r, output


def packet(name, z, seen, raw, r, output):
    if output is None:
        assert r["failure"]
        return
    if name == "general":
        assert ink.visual_hash(ink.photo(raw)) == ink.visual_hash(
            output.turn.page.picture()
        )
        r.update(responses.archive(z, seen, output.answer))
    else:
        for k, value in output.items():
            h = pictures.rawsha(value)
            if h not in seen:
                z.writestr(h, value)
                seen.add(h)
            r[k] = h


def visit(name, model, bound, sources, rules):
    rows, archive = material(name)
    if rows.exists() or archive.exists():
        raise FileExistsError("Unchanged replies required")
    seen = set()
    counts = Counter()
    total = 0.0
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:

        def stream():
            nonlocal total
            for info, raw, q in entries(bound, sources, name != "compact"):
                r, output = timed(name, model, raw, q, info["language"], rules)
                packet(name, z, seen, raw, r, output)
                total += r["elapsed"]
                counts["total"] += 1
                counts[info["kind"] + "/" + info["language"] + "/" + info["view"]] += 1
                if r["failure"]:
                    counts["failures"] += 1
                if counts["total"] % (1024 if name == "compact" else 32) == 0:
                    print("written", name, counts["total"], round(total, 3), flush=True)
                yield dict(**info, **r)

        manifest = save_rows(rows, stream())
    expect = (
        20618 + sum(x["kept"] for x in sources["pages"].values())
        if name == "compact"
        else sources["selection"]["questions"]
    )
    assert counts["total"] == expect
    return dict(
        answers=manifest,
        archive=sha(archive),
        members=len(seen),
        counts=dict(counts),
        elapsed=total,
    )


def main(name, source, key):
    t = perf_counter()
    cg = c.bounds(20, True)
    assert name in PANELS
    out = c.OUT / ("emit-" + name + ".json")
    if out.exists():
        raise FileExistsError(out)
    DIR.mkdir(parents=True, exist_ok=True)
    binding = bindings(source, key)
    book = train.release(key)
    sources = c.verify(source)
    with job(0.94) as w:
        opened = energy(w.gpus)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        phase = perf_counter()
        model, parameters = install(name, key, book, w.device)
        torch.cuda.synchronize()
        startup = perf_counter() - phase
        # The first teaching page is excluded from both evaluation panels.
        r = next(c.project.rows("train", c.read(c.sources.OUT)))
        raw = c.encode(
            c.sources.printing.Print(r["language"]).print(r["passage"])[0], "clean"
        )
        sample, _ = timed(name, model, raw, r["question"], r["language"], book["rules"])
        assert sample["failure"] is None
        result = visit(name, model, binding, sources, book["rules"])
        cost = train.usage(cg, t, w, opened)
    assert binding == bindings(source, key)
    write(
        out,
        dict(
            name=name,
            bindings=binding,
            restore=startup,
            warmup=sample["elapsed"],
            meta=parameters,
            cost=cost,
            **result,
        ),
    )
    print(name, sha(out), result["counts"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
