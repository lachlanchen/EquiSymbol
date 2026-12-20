"""Reproduce the authored notes. These images contain the inputs only."""

from io import BytesIO
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

FONTS = Path("/usr/share/fonts/opentype/noto")
EXAMPLES = Path("equisymbol/sight_ui/examples")
DEST = Path("evidence/stream-v1/sight")
NOTES = dict(
    zip(
        ("parcel", "train", "calendar", "umbrella"),
        [
            [
                "en",
                [
                    "Nina delivered a parcel to the museum.",
                    "Omar delivered a parcel to the bakery.",
                ],
                [
                    "Where did Nina deliver a parcel?",
                    "Where did Omar deliver a parcel?",
                ],
                ["the museum", "the bakery"],
            ],
            [
                "zh",
                ["周六早上，李明坐火车去了武汉。", "周六晚上，王芳坐火车去了苏州。"],
                ["李明坐火车去了哪里？", "王芳坐火车去了哪里？"],
                ["武汉", "苏州"],
            ],
            [
                "en",
                [
                    "The workshop meets on Tuesday this week.",
                    "The concert takes place on Friday instead.",
                ],
                ["When is the workshop?", "When is the concert?"],
                ["Tuesday", "Friday"],
            ],
            [
                "zh",
                ["在图书馆借走红色雨伞的是赵敏。", "把蓝色雨伞还给门卫的是张博。"],
                ["谁借走了红色雨伞？", "谁归还了蓝色雨伞？"],
                ["赵敏", "张博"],
            ],
        ],
        strict=True,
    )
)


def picture(lines, face):
    f = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/Noto" + face + "CJK-Regular.ttc", 28, index=2
    )
    im = Image.new(
        "L",
        (48 + max(int(f.getlength(line)) for line in lines), 24 + len(lines) * 48),
        255,
    )
    paint = ImageDraw.Draw(im)
    for y, line in enumerate(lines):
        paint.text((23, 35 + 48 * y), line, 0, font=f, anchor="lm")
    buffer = BytesIO()
    im.save(buffer, format=("JPEG" if face == "Serif" else "PNG"), quality=85)
    return buffer.getvalue()


def sources(key, v, q):
    language, original, queries, answers = NOTES[key]
    rows = [s.replace(answers[j], answers[j ^ v]) for j, s in enumerate(original)]
    return (
        picture(rows, "Sans"),
        picture([queries[q]], "Serif"),
        queries[q],
        answers[q ^ v],
    )


def reproduce(save=False):
    for key in NOTES:
        for v in range(2):
            for q in range(2):
                page, question, _, _ = sources(key, v, q)
                for path, data in [
                    (f"{key}-page-{v}.png", page),
                    (f"{key}-question-{q}.jpg", question),
                ]:
                    p = EXAMPLES / path
                    if save and not p.exists():
                        p.write_bytes(data)
                    if p.read_bytes() != data:
                        raise ValueError(p)


if __name__ == "__main__":
    reproduce(sys.argv[1:] == ["--write"])
