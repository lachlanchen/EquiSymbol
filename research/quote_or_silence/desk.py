"""Four authored desk examples for the fixed Deep reader. No benchmark selection."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from io import BytesIO
import torch
from PIL import Image
from equisymbol import read_quote as app
from radial.ilm.tokens import Pieces, vocabulary, lexicon
from radial.stream_folio import Glyph
from research.visual_reading.reserve import Print, encode
from research.visual_evidence import grade as prior

OUT = Path("evidence/stream-v1/quote-or-silence")
QUESTIONS = OUT / "desk-questions.json"
DESK = OUT / "desk"


def packed(value):
    return Pieces.native(vocabulary().encode(value))


def readback(data):
    return app.Carrier.receive(lexicon(), data).ink


def target(passages, response, paper, assets, mode):
    p, goal, ink = passages
    if mode in ("photo", "both", "jpeg"):
        with Image.open(BytesIO(paper)) as page:
            answer = readback(assets["answer.eqg"])
            assert answer.cells == tuple(
                Glyph.from_image(page.crop(box)) for box in response["boxes"]
            )
        chosen = ink.covered(response["boxes"])
        if goal is None:
            return None
        i = p.index(goal)
        return bool(chosen) and chosen == (set(range(i, i + len(goal))) & ink.visible)
    if goal is None:
        return None
    left, right = response["interval"]
    return p[left:right] == goal


@torch.inference_mode()
def desk(where, model):
    rows = []
    where.mkdir(exist_ok=False)
    assert (
        sha256(QUESTIONS.read_bytes()).hexdigest()
        == "d8c0bffa2ecbf9b0722d88572fbb0f587a205f05bf203b2840cf588d453d32cd"
    )
    for doc in json.loads(QUESTIONS.read_bytes()):
        d = where / doc["id"]
        d.mkdir()
        printer = Print(doc["language"])
        p = doc["page"]
        page, layout = printer.print(p)
        ink = prior.Marks(layout, page.size)
        paper = encode(page, "clean")
        (d / "page.png").write_bytes(paper)
        for i, entry in enumerate(doc["items"]):
            q, goal = entry["question"], entry["answer"]
            dt, ft = app.read(model, q, p)
            raw = encode(printer.print(q)[0], "clean")
            if i == 0:
                (d / "page.eqg").write_bytes(ft["page.eqg"])
                (d / "question.png").write_bytes(raw)
            packet = (d / "page.eqg").read_bytes()
            assert packet == ft["page.eqg"]
            for mode, source, question in (
                ("typed", p, q),
                ("native", packed(p), packed(q)),
                ("glyph", readback(packet), q),
                ("photo", paper, q),
                ("both", paper, raw),
                ("jpeg", encode(page, "jpeg"), q),
            ):
                detail, assets = (
                    (dt, ft) if mode == "typed" else app.read(model, question, source)
                )
                if mode in ("native", "glyph"):
                    assert detail["interval"] == dt["interval"] and ft == assets

                loc = target((p, goal, ink), detail, source, assets, mode)
                row = dict(
                    id=doc["id"],
                    question_index=i,
                    mode=mode,
                    text=detail["text"],
                    location=loc,
                    spelling=None if goal is None else detail["text"] == goal,
                    released=True,
                    interval=detail["interval"],
                    boxes=detail["boxes"],
                    output_sha256={
                        k: h
                        for k, h in detail["files"].items()
                        if k.startswith(("answer.", "spelling."))
                    },
                )
                rows.append(row)
                if mode == "photo":
                    for k in row["output_sha256"]:
                        (d / (str(i) + "-" + k)).write_bytes(assets[k])
    counts = {}
    for m in sorted(set(r["mode"] for r in rows)):
        yes = [r for r in rows if r["mode"] == m and r["location"] is not None]
        counts[m] = dict(
            supported=len(yes),
            located=sum(int(r["location"]) for r in yes),
            spelled=sum(int(r["spelling"]) for r in yes),
            unsupported_releases=sum(
                1 for r in rows if r["mode"] == m and r["location"] is None
            ),
        )
    return dict(
        examples_sha256=sha256(QUESTIONS.read_bytes()).hexdigest(),
        reader=app.s.READER,
        method=sha256(Path(app.__file__).read_bytes()).hexdigest(),
        exercise=sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=rows,
        counts=counts,
        files={
            p.relative_to(where).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(where.rglob("*"))
            if p.is_file()
        },
    )


def main():
    torch.set_num_threads(1)
    model = app.s.System.load(app.s.DEEP, app.s.READER, device="cpu", capture=False)
    if DESK.exists():
        raise FileExistsError(DESK)
    with TemporaryDirectory(dir=OUT) as tmp:
        where = Path(tmp) / "desk"
        report = desk(where, model)
        (where / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        where.rename(DESK)
    print(report["counts"])


if __name__ == "__main__":
    main()
