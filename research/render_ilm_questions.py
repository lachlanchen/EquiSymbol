"""Build the two camera rolls without access to the title or answer rosters."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import sys
import zipfile
import PIL
from PIL import Image, ImageFont, ImageDraw, features
from fontTools.ttLib import TTFont
from research import stream_dialogue_inputs as books, stream_dialogue_panel as panel
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/page-encoder/writing/library/photographs/")
PRIVATE = Path(".local/stream-v1/page-encoder/writing/library/photographs/")
PLAN = PUBLIC / "protocol.md"
ID = "095392981787de8e3e720ad57d3947d15e0f8219b4c15e23dc1c376747cfcbdd"
PANEL = "a922b711b3fc6ab2add43186fc60b3d889271da0be295f21b467190f2da48ef0"
ROLL = PRIVATE / "screens.zip"
SEAL = PUBLIC / "sources.json"
NAMES = ("Sans", "Serif")
FONTS = {
    face.lower(): Path(f"/usr/share/fonts/opentype/noto/Noto{face}CJK-Regular.ttc") for face in NAMES
}


def bindings():
    if not __debug__ or sha(PLAN) != ID or books.PANEL != PANEL or sha(panel.REPORT) != PANEL:
        raise ValueError("source identity")
    return dict(
        plan=ID,
        questions=PANEL,
        inputs=sha(panel.ASK),
        script=sha(__file__),
        tools={k: sha(f"research/stream_dialogue_{k}.py") for k in ("panel", "inputs", "data")},
        fonts={k: dict(file=v.name, sha=sha(v), index=2) for k, v in FONTS.items()},
    )


def wrap(text, face, width=960):
    """Use actual shaped advances. Keep every character including all spaces."""
    if not text or len(text.splitlines()) != 1 or "\n" in text or "\r" in text:
        raise ValueError("Expected one unbroken line")
    lines = []
    line = ""
    for char in text:
        if face.getlength(line + char) > width:
            if not line:
                raise ValueError("a single cell does not fit")
            lines.append(line)
            line = ""
        line += char
    lines.append(line)
    assert all(face.getlength(x) <= width for x in lines) and "".join(lines) == text
    return lines


def print_page(content, face):
    lines = wrap(content, face)
    paper = Image.new("L", (1008, 48 + 48 * len(lines)), 255)
    pen = ImageDraw.Draw(paper)
    for j, line in enumerate(lines):
        start = (24, 24 + 48 * j + 36)
        left, top, right, bottom = pen.textbbox(start, line, font=face, anchor="ls")
        assert left > 0 and right < 1008 and top > 0 and bottom < paper.height
        pen.text(start, line, anchor="ls", fill=0, font=face)
    buf = BytesIO()
    paper.save(buf, "PNG")
    with Image.open(BytesIO(buf.getvalue())) as check:
        assert check.tobytes() == paper.tobytes() and check.info == {}
    return buf.getvalue(), len(lines)


def sources(pin):
    if not pin or sha(SEAL) != pin:
        raise ValueError("source receipt")
    result = read(SEAL)
    assert result["bindings"] == bindings() and sha(ROLL) == result["archive"]
    rows = result["cases"]
    assert len(rows) == 1024 and all(
        r["example"] == i and r["index"] == i // 4 for i, r in enumerate(rows)
    )
    with zipfile.ZipFile(ROLL) as z:
        for row in rows:
            for face in FONTS:
                digest = row["view"][face]
                png = z.read(digest + ".png")
                assert sha256(png).hexdigest() == digest
                yield (
                    {k: row[k] for k in ("example", "index", "language", "form", "reverse", "sha")},
                    face,
                    digest,
                    png,
                )


def render(pin):
    start = perf_counter()
    root = cpu()
    assert ID == pin and not ROLL.exists() and not SEAL.exists()
    binding = bindings()
    questions = panel.inputs(PANEL)
    assert len(questions) == 1024
    cases = []
    for i, item in enumerate(questions):
        assert item["example"] == i and item["index"] == i // 4 and item["language"] in (0, 1)
        cases.append(dict(**{k: v for k, v in item.items() if k != "question"}, view={}))
    stats = {}
    ROLL.parent.mkdir(parents=True, exist_ok=True)
    saved = set()
    with zipfile.ZipFile(ROLL, "x") as z:
        for key, path in FONTS.items():
            face = ImageFont.truetype(path, 32, index=2)
            assert face.getname()[0] == f"Noto {key.title()} CJK SC"
            with TTFont(path, fontNumber=2) as t:
                covered = set(t.getBestCmap())
            absent = Counter()
            rows = Counter()
            bad = 0
            for j, item in enumerate(questions):
                text = item["question"]
                missing = [f"U+{ord(c):04X}" for c in text if ord(c) not in covered]
                absent.update(missing)
                bad += bool(missing)
                png, n = print_page(text, face)
                digest = sha256(png).hexdigest()
                if digest not in saved:
                    z.writestr(zipfile.ZipInfo(digest + ".png"), png)
                    saved.add(digest)
                cases[j]["view"][key] = digest
                rows[n] += 1
            stats[key] = dict(face=face.getname(), row_counts=rows, missing=absent, affected=bad)
            print(key, stats[key], flush=True)
    assert binding == bindings()
    write(
        SEAL,
        dict(
            bindings=binding,
            pillow=PIL.__version__,
            freetype=features.version("freetype2"),
            raqm=features.version("raqm"),
            stats=stats,
            distinct=len(saved),
            archive=sha(ROLL),
            cases=cases,
            cost=receipt(root, start),
        ),
    )
    print("sealed", sha(SEAL), read(SEAL)["cost"], flush=True)


if __name__ == "__main__":
    render(sys.argv[1])
