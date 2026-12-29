"""Prepare visual lessons from teaching addresses. No document index at inference."""

from __future__ import annotations
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from string import ascii_lowercase
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from equisymbol.document_eye import field_sight as eye
from equisymbol.visual_dialogue import ink
from . import study as f, teach
from .study import c

COUNT = 24576
PRINTS = 32768
FRAMES = (
    "Please show {}.",
    "Date for {}?",
    "What date is next to {}?",
    "What is the date of {}?",
    "Find the term {}.",
    "Could you find {} for me?",
    "Could I have the date of {} please?",
    "I am looking for the date of {} in this volume.",
    "Check the date beside {}.",
    "Where do you see {} in the text?",
    "What date accompanies the heading {}?",
    "Show me the entry for the word {}.",
    "On what page does {} occur?",
    "For {}, give the date.",
    "With {}, is there a date?",
    "How old is the term {} according to the entry?",
    "Show the two characters by {}.",
    "When was the word {} first used?",
    "Which number follows {} on the page?",
    "Please find the age shown beside {} here.",
    "Is there a code for {} in this book?",
    "Give the two symbols beside {} in the dictionary.",
    "How does the dictionary date {}?",
    "Which date is assigned to the entry {}?",
    "Can you read the printed date of the word {}?",
    "Which year is given for {}?",
    "What is the code to the right of {}?",
    "Tell me which code I should use for {}.",
    "Give the date code beside {}.",
    "I want to check {}. What is the date?",
    "What does the page say for {} just after its heading?",
    "Find the printed date code for the term {}.",
    "Beside the word {} what is the date?",
    "Could you give the entry for {} from the dictionary?",
    "Does {} have a bracketed number in this edition?",
    "Please read the date in brackets at {}.",
    "{}. When did it appear?",
)
MARGINS = ("‘{}’", "‘{}’", "‘{}’", "‘{}’", '"{}"', "'{}'", "“{}”", "{}", "{}")
FONTS = tuple(
    Path("/usr/share/fonts/truetype")
    / ((name.startswith("DejaVu") and "dejavu") or "liberation")
    / (name + ".ttf")
    for name in (
        "LiberationSans-Regular",
        "LiberationSans-Bold",
        "LiberationSerif-Regular",
        "LiberationSerif-Bold",
        "LiberationMono-Regular",
        "DejaVuSans",
        "DejaVuSans-Bold",
        "DejaVuSerif",
        "DejaVuSerif-Bold",
    )
) + (
    Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"),
    Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"),
)
METHOD = "f6d2352f6569a10daa5f715e3f6f4e54b45763140173830c735dc43bada87078"
INSPECT = "c9383c570667061c59354b8d794b3500a512bdbd6ecca350201ff899697bae1f"
PROGRAM = "crops.json"
MATRIX = "visual.npz"


@lru_cache(maxsize=512)
def font(path, n):
    return ImageFont.truetype(str(path), n)


def render(text, g):
    tag = g.choice(FONTS)
    style = font(tag, g.randrange(17, 38))
    a, b, u, v = style.getbbox(text)
    canvas = Image.new("L", (u - a + 10, v - b + 12), 255)
    ImageDraw.Draw(canvas).text(
        (5 - a, 6 - b), text, font=style, fill=g.randrange(0, 75)
    )
    return canvas


def stamp(word, g, mode):
    if mode == "tiles":
        return eye.question(word)
    if mode == "damaged":
        return ink.snapshot(word, serif=g.random() < 0.55, damage=g.randint(1, 26))
    if mode == "print":
        return ink.snapshot(word, serif=g.random() < 0.5)
    if mode == "additional":
        return render(word, g).convert("RGB")
    raise ValueError("Unknown view")


def curriculum(addresses):
    words = [q["word"] for q in addresses]
    if not words:
        raise ValueError("Missing source words")
    # The additional spelling exercise uses at most four letters.
    g = Random(f.SEED)
    for j in range(COUNT + PRINTS):
        if j % 5 == 0:
            word = "".join(g.choices(ascii_lowercase, k=4))
            if j % 15 == 0:
                word = word[0] + word[1] * 2 + word[-1]
        else:
            word = g.choice(words)
        if j < COUNT:
            text = word
            mode = g.choice(
                ("tiles", "tiles", "damaged", "print", "additional", "additional")
            )
            frame = None
        else:
            frame = g.randrange(len(FRAMES))
            text = FRAMES[frame].format(g.choice(MARGINS).format(word))
            mode = g.choice(
                (
                    "tiles",
                    "tiles",
                    "tiles",
                    "tiles",
                    "tiles",
                    "damaged",
                    "damaged",
                    "damaged",
                    "print",
                    "additional",
                )
            )
        yield dict(
            i=j, word=word, frame=frame, text=text, mode=mode, seed=g.randrange(2**32)
        )


def produce(data):
    marks = defaultdict(list)
    targets = defaultdict(list)
    views = Counter()
    evidence = []
    for row in curriculum(data):
        request = stamp(row["text"], Random(row["seed"]), row["mode"])
        x = eye.query_strip(request)
        if row["frame"] is None:
            loc = "plain" if x.shape[1] == eye.STRIP else "broad"
        else:
            loc = "short" if x.shape[1] == eye.STRIP else "long"
        row.update(bank=loc, index=len(marks[loc]), hash=c.digest(x.tobytes()))
        evidence.append(row)
        marks[loc].append(x)
        targets[loc].append(teach.labels(row["word"]))
        views[row["mode"]] += 1
        if len(evidence) % 4096 == 0:
            print("questions", len(evidence), flush=True)
    pin = c.save(f.W / PROGRAM, evidence)
    table = {k: np.stack(v) for k, v in marks.items()}
    table.update({k + "_letters": np.asarray(v, "u1") for k, v in targets.items()})
    sizes = {k: len(v) for k, v in marks.items()}
    assert (
        sizes["plain"] + sizes.get("broad", 0) == COUNT
        and sizes["short"] + sizes["long"] == PRINTS
    )
    return pin, table, sizes, dict(views)


def main(pin):
    t, bind = f.begin(
        "preparation",
        c.check(f.A / "method.md", METHOD),
        c.check(f.A / "inspect.md", INSPECT),
        f.path("admission"),
        f.path("sources"),
        f.S / "field_sight.py",
        f.S / "pages.py",
        f.R / "prompts.py",
        f.R / "teach.py",
        "equisymbol/visual_dialogue/word_vision.py",
        "equisymbol/visual_dialogue/ink.py",
        "equisymbol/visual_dialogue/point_and_read.py",
        "equisymbol/visual_dialogue/print_run.py",
    )
    status = f.get("admission", pin)
    assert status["qualified"]
    locked = f.get("sources", status["sources"])
    data = f.rows(locked, f.TRAIN)
    book, arrays, count, stats = produce(data)
    aid = c.install(f.W / MATRIX, lambda out: np.savez_compressed(out, **arrays))
    with np.load(f.W / MATRIX, allow_pickle=False) as read:
        assert all(np.array_equal(read[k], v) for k, v in arrays.items())
    f.publish(
        "preparation",
        t,
        bind,
        admission=pin,
        sources=status["sources"],
        teaching=locked["files"][f.TRAIN],
        count=count,
        styles=stats,
        frames=len(FRAMES),
        seed=f.SEED,
        fonts={s.name: c.sha(s) for s in FONTS},
        files={MATRIX: aid, PROGRAM: book},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
