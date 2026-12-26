"""Build the private reading packet from original strokes and numbered reference pages."""

from contextlib import ExitStack
import sys
from zipfile import ZipFile
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png, PIXELS
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, print_run
from research.visual_dialogue import common as c
from . import study as s, seal, write


def board(question, sheet, marks):
    # No arm, address decisions, source title guesses, stop or quality labels.
    paper, boxes = print_run.proof(marks, 1152)
    assert print_run.recover(paper, boxes).cells == tuple(
        g.anonymous() for g in marks.cells
    )
    width = max(1192, question.width, paper.width, sheet.width)
    height = question.height + sheet.height + max(96, paper.height) + 24
    if width * height > PIXELS:
        raise ValueError("Review sheet too large")
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(question, (0, 0))
    canvas.paste(sheet, (0, question.height))
    canvas.paste(paper, (0, question.height + sheet.height + 24), paper.getchannel("A"))
    return png(canvas)


def stack_cards(source, answers, run, *, save=False):
    cards = set()
    keys = {}
    folder = s.W / "cards"
    if save:
        folder.mkdir(exist_ok=True)
    with ExitStack() as stack:
        banks = write.banks(stack)
        z = stack.enter_context(ZipFile(c.check(s.W / "packets.zip", run["archive"])))
        for row, data in zip(source, answers, strict=True):
            if row["index"] >= 8:
                continue
            sheet = write.supplied(row, banks[row["pool"]])[0].render()[0]
            for i, (q, item) in enumerate(
                zip(row["questions"], data["turns"], strict=True)
            ):
                image = ink.snapshot(q["text"])
                assert ink.visual_hash(image) == item["photo"] == q["photo"]
                for arm, views in item["methods"].items():
                    record = views["actual"]
                    if record is None:
                        marks = Folio(())
                    else:
                        h = record["answer"]["packet"]
                        raw = z.read(h + ".eqg")
                        assert c.digest(raw) == h
                        marks = Carrier.receive(lexicon(), raw).ink
                    raw = board(image, sheet, marks)
                    # Collapse only exact visible ties on the same question. Salt with
                    # source hash and turn so that matched sheets never merge questions.
                    key = c.digest(row["rank"] + str(i) + c.digest(raw))
                    file = folder / (key + ".png")
                    if save and not file.exists():
                        c.install(file, lambda f: f.write(raw))
                    assert file.read_bytes() == raw
                    cards.add(key)
                    keys[(row["rank"], i, arm)] = key
    assert len(keys) == 64 and 32 <= len(cards) <= 64
    assert {x.stem for x in folder.glob("*.png")} == cards
    return keys, sorted(cards)


def main(pin):
    start = s.begin("mask")
    p = s.read("sealed", pin)
    run = s.read("write", p["write"])
    source, answers, _ = seal.check(run)
    _, cards = stack_cards(source, answers, run, save=True)
    s.publish(
        "mask",
        start,
        p["bindings"] | s.bind(s.path("sealed"), s.R / "mask.py", c.M / "print_run.py"),
        sealed=pin,
        logical=64,
        distinct=len(cards),
        cards=c.digest("".join(cards)),
    )
    print(len(cards), "private cards. No key or judgment exported.")


if __name__ == "__main__":
    main(*sys.argv[1:])
