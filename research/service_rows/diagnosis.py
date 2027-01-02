"""Describe omissions and insertion errors in the frozen comparison. No rereading."""

import gzip
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from unicodedata import normalize

from . import study as s


def norm(x):
    return "".join(normalize("NFKC", x).split())


def under(box, rect):
    if not box:
        return False
    left, top, right, bottom = rect
    return (
        left <= (box[0] + box[2]) / 2 < right and top <= (box[1] + box[3]) / 2 < bottom
    )


def main(pin):
    t, b, check = s.begin("diagnosis", "check", pin, [s.R / "diagnosis.py"])
    for k, p in [
        ["capture", "e7b48af46e97743d8c244b9c319962c0ed966e919ec43873f951b5fab68e97e0"],
        ["panel", "383c7e6f40d58b42a610ec209fb5ef933b999792cc673eb600280be2f358116a"],
        ["emit", "5f150509983b00342b1b2f9ddc1cb43284c1a460609ee5bf0c4a7d8f3594d4c8"],
        ["grade", "c5f7bc50e4a233661ad99cd3910f465b4bab889514af706ea0ee5dc42b4215e7"],
    ]:
        path = s.A / (k + ".json")
        record = s.c.read(path, p)
        b[str(path)] = p
        for name, signature in record["files"].items():
            s.c.check(s.W / name, signature)
    pages = json.loads((s.W / s.PAGES).read_text())

    def read(name):
        with gzip.open(s.W / name) as f:
            return [json.loads(line) for line in f]

    q, r, g = map(read, (s.PANEL, s.RECORDS, "answers.checked.jsonl.gz"))
    assert len(q) == len(r) == len(g) == check["questions"]
    diff = Counter()
    errors = {}
    for page in pages:
        ex = next(
            row
            for row, x in zip(r, q)
            if x["panel"] == page["index"] and x["view"] == "screen"
        )
        text = ex["text"]["input"]
        cuts = ex["trace"]["picture"]["cuts"]
        assert len(text) == len(cuts)
        for v in page["rows"]:
            for f in ("name", "address", "phone"):
                glyphs = norm(
                    "".join(a for a, box in zip(text, cuts) if under(box, v[f]["box"]))
                )
                target = norm(v[f]["text"])
                for op, i, j, u, w in SequenceMatcher(
                    None, target, glyphs, autojunk=False
                ).get_opcodes():
                    if op == "replace" and j - i == w - u == 1:
                        diff[page["lang"], f, target[i:j], glyphs[u:w]] += 1
    for x, y, z in zip(q, r, g, strict=True):
        if (
            x["mode"] == "answer"
            and x["row"] is not None
            and not z["counts"]["correct"]
        ):
            goal = norm(pages[x["panel"]]["rows"][x["row"]][x["role"]]["text"])
            a = norm(y["output"]["text"])
            which = (
                "empty"
                if not a
                else "equal"
                if a == goal
                else "short"
                if a in goal
                else "long"
                if goal in a
                else "other"
            )
            errors.setdefault("_".join([x["lang"], x["view"], x["role"]]), Counter())[
                which
            ] += 1
    frequent = [[list(k), n] for k, n in diff.most_common() if n >= 2]
    s.close("diagnosis", t, b, {}, check=pin, substring=errors, repeated=frequent)


if __name__ == "__main__":
    main(*sys.argv[1:])
