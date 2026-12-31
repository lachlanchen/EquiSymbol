"""Seal source identities. No text prompts or replies from IFEval here."""

import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from . import study as s
from .study import c, BASE
from .tasks import POSTERS, QA

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def draw(name, lines):
    im = Image.new("RGB", (868, 886), "#fbf9f1")
    context = ImageDraw.Draw(im)
    context.rectangle((0, 0, 868, 175), fill="#214d40")
    font = ImageFont.truetype(str(FONT), size=47, index=2)
    for i, line in enumerate(lines):
        context.text(
            (66, 40 + 99 * i), line, font=font, fill="white" if i < 2 else "#183734"
        )
    from io import BytesIO

    f = BytesIO()
    im.save(f, format="PNG")
    return c.install(BASE / (name + ".png"), lambda fd: fd.write(f.getvalue()))


def main(pin):
    assert pin == s.RULE
    t, b = s.begin(
        "inputs",
        s.ROOT / "tasks.py",
        s.ROOT / "enroll.py",
        FONT,
        s.OLD,
        s.QUESTIONS,
        *sorted(s.EVAL.glob("*.py")),
        "research/page_view/check.py",
        "research/page_view/automatic.py",
        "research/reading_switch/delivery.py",
        s.MATERIAL / "requests.json",
    )
    x = s.population()
    assert len(x) == 95
    posters = {k: draw(k, v) for k, v in POSTERS.items()}
    y = {}
    for name, pic, item in s.office():
        if isinstance(pic, Path):
            b.update(c.pins([pic]))
        if isinstance(item, dict):
            old = c.read(item["record"])
            b.update(c.pins([item["record"]]))
            y[name] = dict(
                source=c.sha(pic),
                question=c.digest(item["question"]),
                accepted=old["reply"]["text"] == item["expected"],
                reader=old["reply"]["engine"],
            )
    assert len(y) == 21
    s.end(
        "inputs",
        t,
        b,
        before=541,
        earlier=64,
        selected=96,
        excluded={
            "2292": "Pitch with an unverified medical claim, omitted before inference."
        },
        tasks=[dict(key=v["key"], prompt=c.digest(v["prompt"])) for v in x],
        office=c.sha(s.ROOT / "tasks.py"),
        threads=len(QA),
        art=posters,
        reading=y,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
