"""Bind only the Chinese training questions and paragraphs to the recorded print course.

Serialize no answer or candidate index. Tokenize the two fields separately,
so the passage tokenization cannot change when removing question content.
"""

from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
from importlib.metadata import version

import numpy as np
from tokenizers import Tokenizer

from radial.ilm.mentor import Link
from research import prepare_stream_parallel as printed
from research.chat_assets import CHECKPOINT, WEIGHTS
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

pairs = printed.pairs
PUBLIC = Path("evidence/stream-v1/jepa/semantics")
PRIVATE = Path(".local/stream-v1/jepa/semantics")
PLANNED = "e7cf287cbb4308baf0863dc65d203338af52e564a5ecc3ce5bfdff1f64889817"
COURSE = "28fa04b26a6ad2345bcd5f046d276c1900c61b6ae5b2f0236564f483473f4609"
WEIGHT = CHECKPOINT / "model.safetensors"
CONFIG = "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
VOCAB = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
REPORT = PUBLIC / "pages.json"
STORE = PRIVATE / "teacher-inputs.gz"
CODE = (
    "research/ilm_semantic_pages.py",
    "radial/ilm/mentor.py",
    "radial/ilm/prediction.py",
    "research/chat_assets.py",
    "research/stream_exam_kit.py",
    "research/stream_legend.py",
)


def bind():
    if (
        not __debug__
        or sha(PUBLIC / "protocol.md") != PLANNED
        or sha(WEIGHT) != WEIGHTS
        or sha(CHECKPOINT / "config.json") != CONFIG
        or sha(CHECKPOINT / "tokenizer.json") != VOCAB
    ):
        raise ValueError("Changed protocol or teacher assets")
    printed.verify(COURSE)
    return dict(
        plan=PLANNED,
        weights=WEIGHTS,
        config=CONFIG,
        vocab=VOCAB,
        tokenizers=version("tokenizers"),
        course=COURSE,
        code={p: sha(p) for p in CODE},
    )


def recover():
    # Use question and passage channels from the old CMRC training ledger.
    old = pairs.old
    ledger, _ = old.rows()
    codec, _ = old.prior.prior.language()
    book = old.prior.Data()
    for r in ledger[ledger["task"] == 1]:
        a = book.idx[int(r["old"]) - 1]
        x = int(a["tokens"])
        pieces = book.words[x : x + int(a["m"])].tolist()
        q = old.prior.prior.content(old.prior.USER, pieces, codec)
        p = old.prior.prior.content(old.prior.PICTURE, pieces, codec)
        yield "cmrc", str(int(r["example"])), q, p
    name = "drcd/DRCD_training.json"
    if sha(pairs.raw(name)) != pairs.PINS[name]:
        raise ValueError("Training source changed")
    for _, para in pairs.named(read(pairs.raw(name))["data"]):
        for row in para["qas"]:
            yield "drcd", row["id"], row["question"], para["context"]


def single(tokenizer, text):
    token = tokenizer.encode(text, add_special_tokens=False).ids
    if len(token) != 1 or tokenizer.decode(token, skip_special_tokens=False) != text:
        raise ValueError("Expected one literal separator")
    return token[0]


def encode(tokenizer, text):
    v = tokenizer.encode(text, add_special_tokens=False)
    if not v.ids or tokenizer.decode(v.ids, skip_special_tokens=False) != text:
        raise ValueError("Tokenized surface cannot be recovered")
    return v


def records(doc, tokenizer, summary):
    lookup = {pairs.digest(c + "/" + i): (c, q, p) for c, i, q, p in recover()}
    roster = np.fromfile(printed.STORE / "roster", printed.INDEX)
    surfaces = np.memmap(printed.STORE / "index", "<u2", "r")
    seen = set()
    for i, r in enumerate(pairs.rows(doc, "training")):
        c, q, p = lookup[r["uid"]]
        assert (
            c == r["corpus"]
            and r["uid"] not in seen
            and pairs.digest(q) == r["prompt"]
            and pairs.digest(p) == r["passage"]
        )
        seen.add(r["uid"])
        for j, name in enumerate(("original", "alternate")):
            raw = roster[2 * i + j]
            a = int(raw["keys"])
            assert (len(q), len(p)) == (raw["question"], raw["page"])
            assert np.array_equal(surfaces[a : a + len(q) + len(p)], r["question"] + r[name])
        u, v = encode(tokenizer, q), encode(tokenizer, p)
        link = Link.of(len(p), v.offsets)
        d = summary[c]
        d.update(
            rows=1,
            questions=len(q),
            marks=len(p),
            ask_tokens=len(u.ids),
            tokens=len(v.ids),
            edges=len(link.marks),
            uncovered=len(p) - len(set(link.marks)),
            repeated=len(link.marks) - len(set(link.marks)),
            empty_tokens=len(v.ids) - len(set(link.pieces)),
        )
        d["longest"] = max(d["longest"], 1 + len(u.ids) + len(v.ids))
        yield [i, len(q), len(p), u.ids, v.ids, v.offsets]
    assert 2 * len(seen) == len(roster)


def verify(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Missing input pin")
    doc = read(REPORT)
    if doc["bindings"] != bind() or sha(STORE) != doc["inputs"]:
        raise ValueError("Projection changed")
    return doc


def main(pin):
    start = perf_counter()
    cg = cpu()
    if not pin or pin != PLANNED or REPORT.exists() or STORE.exists():
        raise FileExistsError(REPORT)
    bindings = bind()
    tokenizer = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))
    separator = single(tokenizer, "\n")
    blank = single(tokenizer, " ")
    doc = pairs.closed(printed.MATERIAL)
    summary = {k: Counter() for k in ("cmrc", "drcd")}
    digest = save_rows(STORE, records(doc, tokenizer, summary))
    count = sum(x["rows"] for x in summary.values())
    assert count == doc["training"]["questions"] == sum(1 for _ in load_rows(STORE, digest))
    result = dict(
        bindings=bindings,
        counts=summary,
        requests=count,
        inputs=digest,
        bytes=STORE.stat().st_size,
        separator=separator,
        blank=blank,
        cost=receipt(cg, start),
    )
    assert result["cost"]["swap_bytes"] == 0
    write(REPORT, result)
    print(sha(REPORT), summary, result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
