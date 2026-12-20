"""Compare whole visible cells before considering any requested text."""

from collections import Counter
from hashlib import sha256
from struct import pack

from equisymbol.visual_dialogue import letterpress as lp, ink
from research.visual_dialogue import common as c
from . import choose as d, prepare


def audit():
    start = c.start()
    binding = {
        str(d.E / "method.md"): prepare.METHOD,
        **c.pins(
            [
                d.P / "inventory.py",
                c.M / "letterpress.py",
                c.M / "ink.py",
                "radial/stream_folio.py",
            ]
        ),
    }
    c.verify(binding)
    atlas = lp.alphabet()
    # Aggregate via dimensions and actual RGBA bytes instead of the runtime digest.
    rectangles = {}
    missing = 0
    hashes = sha256()
    reverse = Counter()
    for label in lp.repertoire():
        try:
            g = ink.letter(label)
        except ValueError:
            missing += 1
            continue
        stem = (g.width, g.height, g.rgba)
        rectangles.setdefault(stem, []).append(label)
        assert label in atlas[g.digest] and g == g.anonymous()
        hashes.update(pack(">III", ord(label), g.width, g.height) + g.rgba)
        index = ink.face_index(label)
        if index is not None:
            reverse[index] += 1
    histogram = Counter(len(chars) for chars in rectangles.values())
    aliases = []
    for labels in rectangles.values():
        g = ink.letter(labels[0])
        assert tuple(labels) == atlas[g.digest]
        for char in labels:
            value = lp.letter(ink.letter(char), atlas)
            assert value == (char if len(labels) == 1 else None)
        if len(labels) > 1:
            aliases.append(dict(characters=labels, tile=g.digest))
    assert len(rectangles) == len(atlas) == sum(histogram.values())
    banks = {ink.FACES[i][0]: c.sha(ink.FONT_HOME / ink.FACES[i][0]) for i in reverse}
    doc = dict(
        bindings=binding,
        fonts=banks,
        stream=hashes.hexdigest(),
        rendered=sum(len(v) for v in rectangles.values()),
        distinct=len(rectangles),
        unavailable=missing,
        labels_per_shape={str(k): v for k, v in sorted(histogram.items())},
        aliases=aliases,
        cost=c.cost(start),
    )
    print(
        c.save(d.E / "inventory.json", doc),
        doc["rendered"],
        doc["distinct"],
        histogram,
        missing,
        doc["cost"],
    )


if __name__ == "__main__":
    audit()
