"""Verify all transfer addresses, inspect complete saved EQG and PNG records."""

from collections import Counter
from PIL import Image
import json
import statistics
import sys

from equisymbol import language
from equisymbol.visual_dialogue import ink, print_run, page_phase
from . import study as s
from .study import c
from research.novel_pages import study as n

KEYS = ("article", "question", "layout")
CHECK = ("packet", "marks", "source", "shown", "size", "steps", "answer", "stop")


def address(d):
    return tuple(d[k] for k in KEYS)


def compare(actual, wanted):
    return [k for k in CHECK if actual[k] != wanted[k]]


def saved(name, rec):
    p = s.DEST / name
    data = json.loads((p / "reply.json").read_bytes())
    c.verify({str(p / k): v for k, v in data["files"].items()})
    assert (
        data["files"]["answer.eqg"] == rec["packet"]
        and data["files"]["decisions.eqg"] == rec["marks"]
    )
    assert (
        rec["answer"] == data["text"]
        and rec["steps"] == len(data["feedback"])
        and rec["stop"] == data["stop"]
    )
    original = language.see(p / "answer.eqg").glyphs
    with Image.open(p / "answer.png") as a:
        assert print_run.recover(a, data["boxes"]) == original
    assert len(original) == rec["size"]
    sheet = language.Source.open(
        p / "source" / ("page" if data["layout"] == "provided" else "sheet")
    )
    raw = sheet.image
    with Image.open(p / "sheet.png") as original, Image.open(p / "view.png") as shown:
        assert ink.visual_hash(original) == rec["source"] == data["sheet"]
        assert ink.visual_hash(shown) == rec["shown"] == data["shown"]
        assert raw.size == original.size and raw.tobytes() == original.tobytes()
        mapping = dict(data["spacing"])
        for key in ("columns", "rows"):
            mapping[key] = tuple(map(tuple, mapping[key]))
        mapping["size"] = tuple(mapping["size"])
        restored = page_phase.Projection(**mapping).recover(shown)
        assert restored.size == raw.size and restored.tobytes() == raw.tobytes()
    return dict(files=len(data["files"]), reply=c.sha(p / "reply.json"), verified=True)


def main(pin, sealed):
    t = s.begin("verify", False)
    release = c.read(s.path("release"), pin)
    c.verify(release["bindings"])
    c.verify({str(s.DEST / k): v for k, v in release["files"].items()})
    record = n.read("sealed", sealed)
    assert record["closed"] and record["reserve"] == release["reserve"]
    old = [
        r for r in c.consume(n.LEDGER, record["ledger"]) if r["mode"] == "flow_plane"
    ]
    by_id = {address(r): r for r in old}
    assert len(by_id) == len(old) == release["count"] == 768
    issued = [
        json.loads(line)
        for line in (s.DEST / "records.jsonl").read_bytes().splitlines()
    ]
    assert len(issued) == len(by_id) and set(by_id) == set(map(address, issued))
    difference = Counter()
    same = Counter()
    wrong = []
    timings = []
    saved_cases = {}
    for index, row in enumerate(issued):
        origin = by_id[address(row)]
        mismatched = compare(row, origin)
        if mismatched:
            wrong.append(dict(index=index, fields=mismatched))
            difference.update(mismatched)
        else:
            same[row["layout"]] += 1
        timings.append(row["seconds"])
        if index < 2:
            saved_cases[row["layout"]] = saved(row["layout"], row)
    examples = release["examples"]
    for k, v in examples.items():
        saved_cases[k] = saved(k, v)
    same_question = {
        k: compare(examples[k], examples["second"])
        for k in ("stream", "photo", "question")
    }
    bound = release["bindings"] | c.pins(
        [s.path("release"), n.path("sealed"), s.R / "verify.py"]
    )
    s.publish(
        "verify",
        t,
        bound,
        release=pin,
        sealed=sealed,
        sample=len(issued),
        checks=CHECK,
        verified=saved_cases,
        examples=same_question,
        matches=same,
        mismatch=difference,
        first=wrong[0] if wrong else None,
        elapsed_s=sum(timings),
        median_s=statistics.median(timings),
        tail_s=sorted(timings)[729],
        passed=not wrong and not any(same_question.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
