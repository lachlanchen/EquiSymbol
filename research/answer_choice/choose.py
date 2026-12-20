"""Screens for an image-only choice between three writing operations."""

from collections import Counter, defaultdict
from pathlib import Path
from itertools import chain
import csv
import sys

from equisymbol.visual_dialogue import ink, prompt
from research.visual_dialogue import common as c, corpus
from research.visual_library import choose as vl
from research.inline_glyphs import choose as mx
from research.scan_alphabet import choose as sc

R = Path("research/answer_choice")
E = c.BASE / "answer-choice"
W = c.HOME / "answer-choice"
ID = ("write", "quote", "compose")
PLAN = "463642d6ad9a57ef4af2316d26655525d686af2a930a0f84c001fdf98668ff68"
CORPUS = "2ce318888d859f7f13a87c11b5bf0a06a368e3361e774f102b56986686ae1d37"
DIALOGUE = "27ece977721b7e78f163ac923c476e43742deae3d1e9226645bd8750ca60ed45"
LIBRARY = "44df9284c022d0b7103e01f211edeea7158814e2a422bff3f53cbc02fdb2e693"
MIX = "c0f8baed0bce796e303ba294164cce32bacd0b84381031058ab9fa42bc2ed7bd"
PLATES = "d1b212faec54f6fcb1c191627e1d11c0b20b61d99600347c9d6ed208db8e3aa0"


def bindings():
    return {
        **c.pins(
            [
                R / "choose.py",
                E / "transfer.tsv",
                E / "instruction.tsv",
                c.R / "corpus.py",
                c.R / "common.py",
                vl.R / "choose.py",
                mx.R / "choose.py",
                "research/scan_alphabet/choose.py",
                c.M / "ink.py",
                c.M / "prompt.py",
            ]
        ),
        **c.pins(ink.FONT_HOME / f for f, _ in ink.FACES),
        str(E / "protocol.md"): PLAN,
        str(c.E / "training.json"): CORPUS,
        str(c.E / "panel.json"): DIALOGUE,
        str(vl.E / "requests.json"): LIBRARY,
        str(mx.E / "requests.json"): MIX,
        str(sc.E / "sources.json"): PLATES,
    }


def row(source, family, question, action):
    text = prompt.drawable(question)
    return dict(
        source=source,
        family=c.digest(str(family)),
        text=text,
        action=action,
        key=c.identity(text),
    )


def triplets(kind):
    with (E / (kind + ".tsv")).open() as f:
        table = list(csv.DictReader(f, delimiter="\t"))
    assert (
        len({r["subject"] for r in table})
        == len(table)
        == dict(transfer=24, instruction=32)[kind]
    )
    for r in table:
        assert len(r) == 4 and all(r.values())
        for label in ID:
            yield row(kind, r["subject"], r[label], label)


def sources(held):
    for d in c.roster(DIALOGUE) if held else corpus.training(CORPUS):
        yield row(
            "dialogue", d["family"] if held else d["pair"], d["question"], "write"
        )
    part = "review" if held else "fit"
    for record in vl.source(LIBRARY, part):
        for q in record["questions"]:
            yield row("library", record["family"], q["text"], "quote")
    for record in mx.source(MIX, part):
        count = 6 if held else 4
        assert len(record["questions"]) == count
        for i, q in enumerate(record["questions"]):
            if not held:
                assert (i + 1 == count) == all(p["picture"] for p in q["pieces"])
            yield row(
                "inline",
                record["family"],
                q["text"],
                "quote" if i + 1 == count else "compose",
            )
    if held:
        originals = c.read(sc.E / "sources.json", PLATES)
        for r in originals["cases"]:
            i = r["ordinal"]
            batch = sc.inputs(i)
            assert r["questions"] == [q["prompt"] for q in batch]
            for q in batch:
                yield row(
                    "scan",
                    i,
                    q["question"],
                    "compose" if q["kind"] == "mixed" else "quote",
                )


def screen(records, blocked=(), cap=None):
    seen = defaultdict(list)
    all_rows = Counter()
    for r in records:
        seen[r["key"]].append(r)
        all_rows[r["source"]] += 1
    drops = Counter()
    keep = []
    counts = Counter()
    for key in sorted(seen, key=lambda k: c.digest("choice-1" + k)):
        batch = seen[key]
        if len({r["action"] for r in batch}) > 1:
            drops["conflict"] += 1
        elif key in blocked:
            drops["held"] += 1
        elif cap and counts[batch[0]["action"]] >= cap:
            drops["above_cap"] += 1
        else:
            keep.append(dict(batch[0], uses=len(batch)))
            counts[batch[0]["action"]] += 1
    return keep, dict(
        source_rows=all_rows,
        distinct=len(seen),
        excluded=drops,
        counts=counts,
        by_source=Counter(r["source"] for r in keep),
    )


def draw(r, alt):
    return ink.snapshot(
        r["text"], serif=alt, damage=1 + int(r["key"][:8], 16) % 31 if alt else 0
    )


def collect():
    start = c.start()
    pins = bindings()
    c.verify(pins)
    hold = list(sources(True))
    probe = list(triplets("transfer"))
    supplement = list(triplets("instruction"))
    assert len({r["family"] for r in probe + supplement}) == 56
    blocked = {r["key"] for r in hold + probe}
    assert not blocked.intersection(r["key"] for r in supplement)
    assert len({r["key"] for r in probe + supplement}) == len(probe + supplement)
    fit, counts = screen(sources(False), blocked | {r["key"] for r in supplement}, 4096)
    evaluation, held_counts = screen(chain(hold, probe))
    assert sum(r["source"] == "transfer" for r in evaluation) == 72
    print(counts, held_counts, flush=True)
    ledger = {}
    physical = defaultdict(set)
    images = Counter()
    for stage, data in [("review", evaluation), ("fit", fit + supplement)]:
        for k, r in enumerate(data):
            assert r["text"] and r["action"] in ID
            if k % 2048 == 0:
                print(stage, k, len(data), flush=True)
            r.setdefault("uses", 1)
            r["pictures"] = {}
            for v in (
                ["clean", "shift"]
                if stage == "review"
                else ["shift" if int(r["key"][-1], 16) % 2 else "clean"]
            ):
                try:
                    p = draw(r, v == "shift")
                    fingerprint = ink.visual_hash(p)
                except ValueError:
                    if stage != "review":
                        raise
                    fingerprint = None
                if fingerprint:
                    physical[stage].add(fingerprint)
                images[stage + " " + (v if fingerprint else "failed")] += 1
                r["pictures"][v] = fingerprint
        ledger[stage] = c.rows(W / (stage + ".jsonl.gz"), data)
    assert not physical["review"].intersection(physical["fit"])
    receipt = dict(
        bindings=pins,
        fit=counts,
        review=held_counts,
        authored_training=len(supplement),
        images=images,
        files=ledger,
        pixel_overlap=0,
        cost=c.cost(start),
    )
    print(c.save(E / "sources.json", receipt), flush=True)


def inputs(pin, part):
    if part not in ("fit", "review"):
        raise ValueError(part)
    data = c.read(E / "sources.json", pin)
    if data["bindings"] != bindings():
        raise ValueError("changed collection")
    c.verify(data["bindings"])
    return list(c.consume(W / (part + ".jsonl.gz"), data["files"][part]))


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("No arguments expected")
    collect()
