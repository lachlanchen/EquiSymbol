"""Authenticate the training course. Never fetch a development response."""

from base64 import b64encode
from collections import Counter
import sys

import numpy as np
from radial.ilm.tokens import partner_bytes

from equisymbol.document_eye import pages
from equisymbol.visual_dialogue import prompt
from research.document_eye import raw, reserve as src

from . import study as h
from .study import c, z, previous


TURNS = "lessons.gz"


def lesson(record, doc, vocab):
    if not record["allowed"]:
        return "prior_exclusion"
    q = doc["question"]
    if not q.strip() or len(q) > 96:
        return "question_length"
    ink = src.glyphs(q)
    if not ink or not any(ink):
        return "question_ink"
    typed = b"".join(map(pages.bitmap, q))
    assert ink == typed
    text = "".join(doc["answer"])
    if not text.strip():
        return "empty"
    try:
        y = list(vocab.encode(text))
    except (ValueError, UnicodeError):
        return "encoding"
    if not y or max(y) >= prompt.PAD:
        return "role"
    if len(y) > 255:
        return "long"
    assert b"".join(vocab.words[i] for i in y) == text.encode()
    return dict(
        file=record["image"],
        i=record["i"],
        row=record["row"],
        image=record["sha"],
        qid=record["qid"],
        size=record["size"],
        pixels=b64encode(ink).decode("ascii"),
        question=c.digest(ink),
        surface=c.digest(text),
        characters=len(text),
        parts=len(doc["answer"]),
        y=y + [prompt.END],
        order=c.digest("MarkTransfer1/" + record["row"]),
    )


def main(pin):
    t, b = h.start(
        "lessons",
        h.R / "turns.py",
        h.path("reservation"),
        z.R / "reserve.py",
        z.parent.R / "origin.py",
        src.origin.FONT,
    )
    admission, held = h.sources(pin)
    sample = z.read("reservation", previous.PRIOR)
    assert admission["archive"] == sample["archive"]
    vocab = partner_bytes()
    assert len(vocab.words) == prompt.PAD
    archive = z.source(admission["archive"])
    allowed = {u["sha"] for u in held}
    pictured = {u["ink"] for u in held}
    status = Counter()
    out = []
    for (i, line, doc), r in zip(
        raw.rows(archive, "train"), z.lines(sample, "train.gz"), strict=True
    ):
        assert (i, line, doc["image_id"], doc["id"], doc["question"]) == (
            r["i"],
            r["row"],
            r["image"],
            r["id"],
            r["question"],
        )
        item = lesson(r, doc, vocab)
        if isinstance(item, str):
            status[item] += 1
            continue
        assert item["image"] not in allowed and item["question"] not in pictured
        status["admitted"] += 1
        out.append(item)
    assert sum(status.values()) - status["prior_exclusion"] == 11105
    out.sort(key=lambda d: (d["order"], d["i"]))
    assert len({r["order"] for r in out}) == len(out)
    n = np.array([len(u["y"]) for u in out])
    for j, d in enumerate(out):
        d["index"] = j
    digest = c.rows(h.W / TURNS, out)
    assert out == list(c.consume(h.W / TURNS, digest))
    h.publish(
        "lessons",
        t,
        b,
        files={TURNS: digest},
        reservation=pin,
        status=status,
        unique_photos=len({r["image"] for r in out}),
        questions=len(out),
        multiple_parts=sum(r["parts"] > 1 for r in out),
        characters=sum(r["characters"] for r in out),
        decisions=int(n.sum()),
        above_96=int((n > 96).sum()),
        percentiles=np.percentile(n, [0, 10, 50, 90, 100]).tolist(),
        order=c.digest("".join(x["row"] for x in out)),
        qualified=len(out) >= 7000,
    )
    print(status, int(n.sum()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
