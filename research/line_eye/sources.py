"""Source-only bridge. No title, answer, inference output or evaluation page lookup."""

from __future__ import annotations

from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from research import render_ilm_questions as old
from research.pointer_width import enroll
from research.stream_legend import read, sha
from radial.ilm.tokens import lexicon

PUBLIC = Path("evidence/stream-v1/page-encoder/writing/library/photographs/lines/")
LOCAL = Path(".local/stream-v1/page-encoder/writing/library/photographs/lines/")
DESIGN = "9915f3041f19e00b7881a89cac9c35b9327db6ca53e2987534de2771930db71b"
HISTORY = "3feed6adead7b9868502de04f45c80a14974bad7db4dccb4ca9a0838400e170c"
PAGES = "c0b87eecf1beffdefb91f4e9721ee78e13b4e55d24b3ca44bed48b2c3ce7f91f"
BROWSER = PUBLIC / "browser.json"
ARCHIVE = LOCAL / "browser.zip"
FONTS = {
    "regular": ("Noto Sans CJK SC", old.FONTS["sans"], 2, 29),
    "ming": ("AR PL UMing CN", Path("/usr/share/fonts/truetype/arphic/uming.ttc"), 0, 25),
}


def bindings():
    if not __debug__ or sha(PUBLIC / "sources.md") != DESIGN:
        raise ValueError("Expected sealed source plan")
    spec = read(old.SEAL)
    assert sha(old.SEAL) == HISTORY and spec["bindings"] == old.bindings()
    assert sha(old.ROLL) == spec["archive"] and enroll.authorize(PAGES)["qualified"]
    return dict(
        plan=DESIGN,
        history=HISTORY,
        families=PAGES,
        source=sha(__file__),
        former=sha(old.__file__),
        codec=sha("radial/ilm/tokens.py"),
        fonts={
            k: dict(family=n, file=path.name, sha=sha(path), index=i, px=size)
            for k, (n, path, i, size) in FONTS.items()
        },
    )


def text_inputs():
    """Match a decoded visual question to its original transcript digest and native reprint."""
    joint = lexicon()
    closed = set()
    doc = enroll.authorize(PAGES)
    for case, row in zip(doc["cases"], enroll.requests(PAGES), strict=True):
        for lang in (0, 1):
            v = row["questions"][2 * lang]
            assert v["language"] == lang and v["reverse"] == 0
            assert case["questions"][2 * lang]["question"] == v["question"]
            p = enroll.unpack(joint, v["wire"], v["source"])
            names = [joint.known(g) for g in p.cells]
            assert len(p) == v["n"] and None not in names, "Non-invertible original"
            text = "".join(names)
            assert text and "\n" not in text and text == text.strip()
            assert enroll.h(text) == v["question"] and v["question"] not in closed
            assert joint.alphabet.spelling.render(text.encode()).strip_labels() == p
            closed.add(v["question"])
            yield (
                dict(
                    split=row["split"],
                    ordinal=row["ordinal"],
                    language=lang,
                    family=case["family"],
                    question=v["question"],
                    visual=v["source"],
                    size=v["n"],
                ),
                text,
            )
    assert len(closed) == 1024


def load(pin):
    if not pin or sha(BROWSER) != pin:
        raise ValueError("First authenticate both browser panels")
    d = read(BROWSER)
    if d["bindings"] != bindings() or sha(ARCHIVE) != d["archive"] or len(d["cases"]) != 2048:
        raise ValueError("Input changed")
    return d


def impressions(pin):
    d = load(pin)
    with ZipFile(ARCHIVE) as z:
        for case in d["cases"]:
            key = case["png"]
            raw = z.read(key + ".png")
            if sha256(raw).hexdigest() != key:
                raise ValueError("Image mismatch")
            yield case, raw
