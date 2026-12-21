"""Close every input and displayed or underlying trajectory before scoring."""

import math
import sys
from zipfile import ZipFile

from equisymbol.visual_dialogue import ink, prompt, reading, reading_field, foveal
from research.reading_field import material, fetch
from research.visual_dialogue import responses
from . import study as s
from .study import c


def boundary(tokenizer, size, mode, question):
    budget = foveal.UNIFORM["full2560" if mode == "open" else mode]
    h, w = reading_field.grid(tuple(size), budget)
    ids = prompt.script(tokenizer, [None, reading_field.ROLE + question], [h * w])
    start = ids.index(prompt.IMAGE_ID)
    offset = start + h * w + 1
    assert ids[offset - 1] == tokenizer.convert_tokens_to_ids("<|vision_end|>")
    return [h, w], len(ids), offset


def individual(z, known, tok, source, record, mode):
    grid, size, bound = boundary(tok, source["size"], mode, source["question"])
    assert source["id"] == record["id"] and record["i"] == source["index"]
    assert record["question"] == c.digest(source["question"])
    assert record["grid"] == grid and record["prefix"] == size
    assert record["reused"] == (bound if mode == "open" else 0)
    assert math.isfinite(record["seconds"]) and record["seconds"] > 0
    assert record["output"]["limit"] == 64
    responses.replay(z, record["output"], known)
    return grid, bound


def validate(z, known, tok, rows, ledger, i):
    order = list(s.order(i))
    item = rows[0]
    assert ledger["order"] == order and set(ledger["arms"]) == set(order)
    assert ledger["index"] == i and ledger["n"] == len(rows)
    assert ledger["rgb"] == item["rgb"] and ledger["encoded"] == item["encoded"]
    assert s.rank(item["rgb"]) == ledger["rank"]
    w, h = item["size"]
    info = ledger["source"]
    assert info["size"] == [w, h] and info["positioned"] and info["regions"] >= 1
    if "heights" in info:
        assert sum(info["heights"]) == h and min(info["heights"]) >= 1
    for name in ("scan_s", "close_s", "archive_s"):
        assert ledger[name] >= 0 and math.isfinite(ledger[name])
    for x in rows:
        assert reading.take(x["question"]).lexical(tok) == x["question"]
    for mode, run in ledger["arms"].items():
        start = run["open_s"]
        assert math.isfinite(start) and (start > 0 if mode == "open" else start == 0.0)
        for x, reply in zip(rows, run["replies"], strict=True):
            grid, bound = individual(z, known, tok, x, reply, mode)
            if mode == "open":
                # 36 layers of 8 heads, 128 coordinates. Keys and values in bfloat16.
                assert ledger["memory"] == dict(
                    grid=grid, prefix=bound, bytes=36 * 8 * 128 * 2 * 2 * bound
                )
    jobs = (rows[-1], rows[0]) if i < s.ISOLATE else ()
    originals = ledger["arms"]["open"]["replies"]
    misses = 0
    for j, (source, record) in enumerate(zip(jobs, ledger["isolation"], strict=True)):
        individual(z, known, tok, source, record, "open")
        agreed = record["output"] == originals[j - 1]["output"]
        misses += int(not agreed)
    return misses


def main(pin):
    from transformers import AutoTokenizer
    from . import emit

    start = s.begin("verified")
    release, binding = s.load("answers", pin)
    assert release["inputs"] == s.ORIGINAL and emit.pins().items() <= binding.items()
    rows, packets = s.output(release)
    binding.update(c.pins([s.R / "audit.py"]))
    items, pages = s.requests()
    raw = emit.originals(items)
    tok = AutoTokenizer.from_pretrained(fetch.SOURCE, local_files_only=True)
    known = set()
    errors = checks = n = t = 0
    with ZipFile(packets) as z:
        for i, (page, out) in enumerate(zip(pages, rows, strict=True)):
            rgb = page[0]["rgb"]
            if rgb != ink.visual_hash(material.picture(raw.pop(rgb))):
                raise ValueError("Different orientation or changed pixels")
            errors += validate(z, known, tok, page, out, i)
            checks += len(out["isolation"])
            n += len(out["arms"]) * len(page)
            if i < s.TIMER:
                t += len(page)
            if i % 50 == 49:
                print("closed", i + 1, "responses", n, flush=True)
        assert len(z.namelist()) == len(known) == release["packets"] and set(
            z.namelist()
        ) == {x + ".eqg" for x in known}
    assert (
        not raw
        and len(items) == release["questions"] == 2801
        and t == release["timing_questions"] == 398
    )
    assert n == 2801 + 2 * t and checks == 2 * s.ISOLATE
    s.publish(
        "verified",
        start,
        binding,
        answers=pin,
        questions=len(items),
        pages=len(rows),
        timing_questions=t,
        regular=n,
        independent=checks,
        isolation_errors=errors,
        archives=len(known),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
