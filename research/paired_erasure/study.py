"""Rebuild source pixels, questions and frozen windows without reading labels."""

from pathlib import Path
from zipfile import ZipFile
from itertools import islice
import re

from equisymbol.visual_dialogue import ink, reading
from research.visual_dialogue import common as c
from research.follow_ink import study as f
from research.paper_view import study as paper, verify as prepared
from research.written_evidence import study as observer, close

ROOT = Path("research/paired_erasure")
E = c.BASE / "paired-erasure"
W = c.HOME / "paired-erasure"
D = W / "native"
DESIGN = "f8214abeba7972ae97eb605f1a5d324909936ebee90e45b2ea9c362ab2156c4e"
KEYS = ("date", "total")
ARMS = ("across", "address")
FILES = ("scans.jsonl.gz", "answers.zip")
RELEASE = c.BASE / "reader-access" / "page.json"


def start(name, mem=8):
    tick = f.start("paired-erasure-" + name, budget=mem)
    c.check(E / "protocol.md", DESIGN)
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    if (
        paper.PAGES != 358
        or tuple(paper.QUESTIONS) != KEYS
        or paper.LIMIT != 64
        or f.LIMIT != 64
    ):
        raise ValueError("Changed design")
    return tick


def save(name, tick, pins, **result):
    c.verify(pins)
    if pins.get(str(E / "protocol.md")) != DESIGN:
        raise ValueError("Missing design")
    p = E / (name + ".json")
    c.save(p, dict(**result, bindings=pins, cost=c.cost(tick)))
    print("recorded", name, c.sha(p), flush=True)


def receipt(name, digest):
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Expected external digest")
    obj = c.read(E / (name + ".json"), digest)
    c.verify(obj["bindings"])
    if obj["bindings"].get(str(E / "protocol.md")) != DESIGN:
        raise ValueError("Different design")
    return obj


def sources():
    return [
        E / "protocol.md",
        ROOT / "study.py",
        paper.R / "study.py",
        paper.R / "verify.py",
        observer.R / "close.py",
        observer.R / "study.py",
        observer.E / "freeze.json",
        observer.E / "scans.json",
        paper.E / "freeze.json",
        paper.E / "emit.json",
        RELEASE,
        f.R / "study.py",
        c.R / "common.py",
        c.R / "responses.py",
    ]


def bind(obs, original, release):
    if not re.fullmatch("[a-f0-9]{64}", release):
        raise ValueError("Missing release")
    reader = c.read(RELEASE, release)
    c.verify(reader["bindings"])
    locked = observer.receipt("freeze", obs)
    if (
        locked["full_view"] != original
        or not locked["results"]["scans"]["writer_intact"]
    ):
        raise ValueError("Unmatched initial answers")
    a = observer.receipt("scans", locked["scans"])
    b = paper.obtain("emit", paper.obtain("freeze", original)["emit"])
    if not (
        a["release"] == b["release"] == release
        and reader["model"] == "page"
        and reader["acceleration"] == "replay"
        and a["phase"] == "scans"
    ):
        raise ValueError("Incompatible readers")
    return reader, a, b


def pages(observations, earlier):
    previous = iter(close.every(observations))
    total = 0
    with ZipFile(paper.D / paper.FILES[2]) as z:
        for i, (entry, scan) in enumerate(
            zip(prepared.records(earlier), paper.roster(), strict=True)
        ):
            first = prepared.logical(entry, "full")
            key = entry["arms"]["full"].get("shared", "full")
            assets = {k: z.read(f"{i}/{key}/{k}") for k in first["files"]}
            if (
                entry["i"] != i
                or entry["scan"] != scan
                or first["source"] != scan["blob"]
                or set(assets) != reading.PAGE
                or {k: c.digest(v) for k, v in assets.items()} != first["files"]
                or first["field"]["box"] != [0, 0, *first["field"]["size"]]
            ):
                raise ValueError("Changed or trimmed page")
            page = reading.restore(assets).picture().convert("RGB")
            real = ink.visual_hash(page)
            pair = list(islice(previous, 2))
            if real != first["visual"] or [q["id"] for q in pair] != list(KEYS):
                raise ValueError("Initial view mismatch")
            for row in pair:
                k = row["id"]
                prior = first["answers"][k]
                if (
                    row["visual"] != real
                    or row["i"] != i
                    or row["source"] != scan["blob"]
                    or row["key"] != scan["key"]
                    or row["limit"] != paper.LIMIT
                    or row["question"] != c.digest(paper.QUESTIONS[k])
                    or row["size"] != list(page.size)
                    or row["grid"] != pair[0]["grid"]
                    or any(
                        row[f] != prior[f]
                        for f in ("record", "packet", "marks", "limit")
                    )
                ):
                    raise ValueError("Wrong initial observation")
            total += 1
            yield i, page, pair
    if next(previous, None) is not None or total != 358:
        raise ValueError("Wrong denominator")


def rows(info):
    if set(info["files"]) != set(FILES):
        raise ValueError("Wrong assets")
    for k, p in info["files"].items():
        c.check(D / k, p)
    yield from c.consume(D / FILES[0], info["files"][FILES[0]])
