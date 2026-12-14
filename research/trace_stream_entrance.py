"""Attribute errors to cells without scoring another answer or training on errors."""

from collections import Counter, defaultdict
from time import perf_counter
from itertools import chain
import sys
from rapidfuzz.distance import Levenshtein
from research import emit_stream_entrance as exp
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read
from research.stream_exam_kit import load_rows

HERE = "research/trace_stream_entrance.py"
OUT = exp.PUBLIC / "breaks.json"


def repairs(target, hyp):
    assert len(target) == len(hyp)
    counts = []
    identities = []
    stats = Counter()
    for i, (x, y) in enumerate(zip(target, hyp, strict=True)):
        right = len(x) == len(y)
        counts.append(y if right else x)
        identities.append(x if right else y)
        margin = min(i % 192, 191 - i % 192, len(target) - i - 1)
        key = "edge" if margin < 8 else "inside"
        stats[key] += 1
        stats[key + "_counts"] += int(not right)
        stats[key + "_identity"] += int(right and x != y)
        stats["too_many"] += int(len(x) < len(y))
        stats["too_few"] += int(len(x) > len(y))
    return stats, counts, identities


def field(codec, original, record):
    gold = codec.project(original)
    target = [[] for _ in original]
    for (a, b), token in zip(gold.spans, gold.ids, strict=True):
        target[a].append(token)
    hyp = []
    pos = 0
    for n in record["counts"]:
        hyp.append(record["top"][pos : pos + n])
        pos += n
    assert pos == len(record["top"]) and len(target) == len(hyp)
    stats, counts, identities = repairs(target, hyp)
    ref = original.encode()
    assert b"".join(codec.vocabulary[x] for x in gold.ids) == ref
    stats.update(fields=1, cells=len(original), addresses=len(gold.ids), bytes=len(ref))
    for name, lists in (("hard", hyp), ("repair_counts", counts), ("repair_identity", identities)):
        proposed = list(chain.from_iterable(lists))
        text = b"".join(codec.vocabulary[x] for x in proposed)
        edits = Levenshtein.distance(gold.ids, proposed)
        stats[name + "_edit"] = edits
        stats[name + "_byte_edit"] = Levenshtein.distance(ref, text)
        stats[name + "_retokenizable"] = int(bool(edits) and text == ref)
        stats[name + "_exact"] = int(not edits)
    return stats


def main(pin):
    start = perf_counter()
    root = cpu()
    if OUT.exists() or not __debug__ or sha(exp.FROZEN) != pin:
        raise ValueError("Use sealed original slots")
    m = read(exp.FROZEN)
    codec, _ = exp.lexicon()
    articles = exp.inputs.check(m["source"])
    raw = "slots.jsonl.gz"
    slots = {s["packet"]: s for s in load_rows(exp.FOLDER / raw, m["files"][raw])}
    totals = defaultdict(Counter)
    for r in articles:
        k = r["task"] + "/" + r["lang"]
        totals[k + "/print"].update(field(codec, r["source"], slots[r["print"]]))
        if r["task"] == "read":
            for q, p in zip(r["questions"], r["ask"], strict=True):
                totals[k + "/question"].update(field(codec, q, slots[p]))
    write(
        OUT,
        dict(
            freeze=pin,
            script=sha(HERE),
            method=sha(exp.PUBLIC / "breaks.md"),
            groups=totals,
            cost=receipt(root, start),
        ),
    )
    print(
        sha(OUT),
        {
            k: [v["hard_edit"], v["repair_counts_edit"], v["repair_identity_edit"]]
            for k, v in totals.items()
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
