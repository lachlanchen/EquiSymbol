"""Exercise page reuse, visual overrides and lossless return on actual checkpoints."""

from __future__ import annotations
import argparse
import gc
from io import BytesIO
from pathlib import Path
from time import perf_counter
from PIL import Image
import torch
from equisymbol import reading_session as sessions
from equisymbol.visual_system import VisualSystem
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_folio import Glyph
from research.emit_stream_inline import cpu, receipt
from research.reading_transfer import emit as transfer
from research.stream_legend import read, sha, write

ROOT = Path("evidence/stream-v1")
FOLDER = ROOT / "page-session"
SMALL = Path(".local/stream-v1/one-model/reading/model")
EXAMPLES = ROOT / "one-model/examples"
PHOTO = "a62791db0ef8265920436c4b89db22b1de5cc1ac56324057967d98dc6caf0993"
MARK = "1b2f787c07f345891fb76df21a5e59d833f92330399159d1a5a39955714c812d"
PROMPTS = (
    ("en", "Who has a red coat?", "The baker wore a red coat. The sailor wore a blue coat."),
    ("zh", "树在哪里？", "院子里有两棵树，水池旁边是草地。"),
)


def expect(flag, msg):
    if not flag:
        raise ArithmeticError(msg)


def readback(page, question):
    result = page.ask(question)
    answer = result.answer
    expect(answer is not None and result.stop == "quoted", "No mechanical quote")
    a, b = answer.left, answer.right
    expect(answer.evidence.cells == page.glyphs(original=True).cells[a:b], "Wrong evidence")
    expect(answer.visual.cells == page.glyphs().cells[a:b], "Wrong working stream")
    return dict(
        index=[a, b],
        spelling=answer.spelling().text,
        boxes=answer.boxes,
        concentration=result.score,
        decision=result.stop,
        original=answer.evidence.fingerprint,
        working=answer.visual.fingerprint,
    )


def typed(model, session, q, p):
    direct = session.open(p)
    first = readback(direct, q)

    def ids(v):
        return Pieces.native(list(vocabulary().encode(v)))

    encoded = session.open(ids(p))
    plain = session.open(direct.glyphs())
    framed = session.open(direct.glyphs().framed())
    for candidate, question in [(encoded, ids(q)), (plain, session.open(q).glyphs()), (framed, q)]:
        expect(candidate.glyphs().cells == direct.glyphs().cells, "Stream mismatch")
        expect(first == readback(candidate, question), "Token, image and separated answers differ")
    out = direct.write(q, maximum=48, pictures_only=True)
    old = model.write(q, source=p, maximum=48, pictures_only=True)
    expect((out.visual.cells, out.reply.stop) == (old.visual.cells, old.reply.stop), "Old pen changed")
    drawn = direct.complete([0, 2], pictures_only=True)
    expect(
        drawn.visual.cells == model.complete(p, [0, 2], pictures_only=True).visual.cells,
        "Old drawing changed",
    )
    return dict(
        input=direct.glyphs().fingerprint,
        quote=first,
        write_stop=out.reply.stop,
        written=out.visual.fingerprint,
        drawn=drawn.visual.fingerprint,
        equal_on=["text", "native_token_ids", "glyphs", "framed_png"],
    )


def audit_classes(page, question):
    """Measure the discrepancy before and after sharing a dot product."""
    reader = page.engine.reader
    q = reader.model.prepare(question).working.visual
    labels, query, keep, _ = reader._question(q)
    state = page._open._state
    raw = sessions.opened._look(state, reader.keys, reader.scale, query, keep)
    x, k, inv = sessions._classes(query, keep)
    fixed = sessions.opened._look(state, reader.keys, reader.scale, x, k).index_select(0, inv)

    def delta(a):
        return max(
            [
                float((a[i] - a[j]).abs().max())
                for i in range(len(q))
                for j in range(i)
                if labels[i] == labels[j]
            ]
            + [0.0]
        )

    expect(delta(fixed) == 0 and torch.isfinite(fixed).all(), "Repeated optical address drift")
    change = float((fixed - raw).abs().max())
    expect(change <= 1e-4, "Unexpected optical change")
    return dict(rows=len(query), distinct=len(x), before=delta(raw), after=delta(fixed), change=change)


def photo(session, raw, mark):
    start = perf_counter()
    page = session.open(raw)
    opened = perf_counter() - start
    q = "Who wore a coat?"
    queries = (q, "What color was the coat?")
    raw_crops = page.glyphs(original=True)
    boxes = page.field.region(0, len(page))
    expect(len(boxes) == len(page), "Missing input rectangles")
    with Image.open(BytesIO(raw)) as picture:
        for cell, rect in zip(raw_crops.cells, boxes, strict=True):
            expect(Glyph.from_image(picture.crop(tuple(rect))) == cell.anonymous(), "Crop drift")
    start = perf_counter()
    checks = [audit_classes(page, x) for x in queries] if page._open is not None else []
    before = [readback(page, x) for x in queries]
    duration = perf_counter() - start
    if page._open is not None:
        for question, reference in zip(queries, before, strict=True):
            direct = session.engine.read(question, raw)
            expect(
                direct.answer.boxes == reference["boxes"]
                and direct.answer.visual.fingerprint == reference["working"]
                and abs(direct.score - reference["concentration"]) <= 1e-3,
                "Fresh camera drift",
            )
    else:
        fresh = session.open(raw)
        expect(
            all(
                reference == readback(fresh, query)
                for reference, query in zip(before, queries, strict=True)
            ),
            "Fresh reading drift",
        )
    k = before[0]["index"][0]
    replacement = page.replace(k, mark)
    expect(
        replacement.glyphs().cells[k] == mark.anonymous()
        and raw_crops == replacement.glyphs(original=True),
        "Edited source pixels changed",
    )
    expect(replacement.field.region(0, len(page)) == boxes, "Edit moved evidence")
    after = [readback(replacement, x) for x in queries]
    unlabeled = page.replace(k, mark.anonymous())
    expect([readback(unlabeled, x) for x in queries] == after, "Label entered visual path")
    original = replacement.replace(k, None)
    for view in (page, original):
        expect([readback(view, x) for x in queries] == before, "Source mutation")
    mixed = session.open(mark, "红色的大衣在哪里？")
    expect(mixed.glyphs().cells[0] == mark.anonymous(), "Unknown sign not preserved")
    reentered = session.open(mixed.glyphs().framed())
    expect(reentered.glyphs().cells == mixed.glyphs().cells, "Unknown sign lost on transfer")
    expect(session.open(page.glyphs().framed()).glyphs() == page.glyphs(), "Picture transfer drift")
    return dict(
        repeated_class_check=checks,
        measured=len(page),
        read_seconds=opened,
        two_questions_seconds=duration,
        questions=list(queries),
        initial=before,
        position=k,
        after=after,
        changed_evidence_scores=sum(
            a["concentration"] != b["concentration"] for a, b in zip(before, after, strict=True)
        ),
        mark=mark.digest,
        raw=raw_crops.fingerprint,
        working=page.glyphs().fingerprint,
        after_removing_edit=original.glyphs().fingerprint,
        mixed=mixed.glyphs().fingerprint,
    )


def evaluate(model, raw, mark):
    session = sessions.Session(model)
    typed_rows = {key: typed(model, session, q, p) for key, q, p in PROMPTS}
    return dict(soft=session.soft, examples=typed_rows, picture=photo(session, raw, mark))


def main(stock, joint):
    start = perf_counter()
    cg = cpu()
    dest = FOLDER / "replay.json"
    if dest.exists():
        raise FileExistsError(dest)
    expect(sha(transfer.OUT) == joint, "Wrong camera/model chain")
    source = EXAMPLES / "print.png"
    new = EXAMPLES / "mark.png"
    expect(sha(source) == PHOTO and sha(new) == MARK, "Wrong specimens")
    with Image.open(new) as im:
        mark = Glyph.from_image(im, text="Z")
    raw = source.read_bytes()
    data = {}
    for system in ("local", "joint"):
        print(system, flush=True)
        if system == "local":
            model = VisualSystem.load(SMALL, stock, device="cpu")
        else:
            model = transfer.load(read(transfer.OUT)["bindings"], "interaction", torch.device("cpu"))[0]
        with torch.inference_mode():
            data[system] = evaluate(model, raw, mark)
        del model
        gc.collect()
    expect(not data["local"]["soft"] and data["joint"]["soft"], "Both cameras required")
    write(
        dest,
        dict(
            usage="Published examples only. Inference integrity, no quality measurement.",
            stock=stock,
            joint=joint,
            photo=PHOTO,
            mark=MARK,
            files={
                str(x.resolve().relative_to(Path.cwd())): sha(x)
                for x in (
                    Path(__file__),
                    Path(sessions.__file__),
                    Path(sessions.EvidenceReader.__module__.replace(".", "/") + ".py"),
                )
            },
            examples=data,
            resources=receipt(cg, start),
        ),
    )
    print(sha(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock")
    p.add_argument("joint")
    main(**vars(p.parse_args()))
