"""Exhaustive physical source checks. No language calls or target files."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
import sys

from PIL import Image

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_edition import portfolio, CAPTIONS
from radial.stream_exchange import loads
from radial.stream_folio import Folio
from radial.stream_raster import Tiles
from radial.stream_reading_room import ReadingRoom
from radial.stream_source_evidence import examine
from radial.stream_tape import Joint
from research import stream_dialogue_inputs as data
from research.stream_dialogue_panel import cpu, sha, read, write, reader, receipt

SOURCE = "44def7ae7ff5486ed4427fd548ddc020a5739814d2784cb49ebe2369e71aa0c7"
BROWSER = "19018fae725479da1952b4608f123309b53f5a5b36aa60b4f9e627b97d9d8313"
INDEX = "808302224d63ffb831cd6736480e17386fb2a16e4219f71e75a48f35f9ef80c1"
BASE = Path("evidence/stream-v1/visible-law")
HERE = BASE / "source"
FILE = HERE / "result.json"
FOLDER = Path(".local/stream-v1/visible-law/workspace")


def pixels(g):
    return g.width, g.height, g.rgba


def change(page, j):
    cell = page.cells[j]
    new = replace(cell, rgba=bytes((cell.rgba[0] ^ 1,)) + cell.rgba[1:])
    return Folio(page.cells[:j] + (new,) + page.cells[j + 1 :])


def same_editions(native, source, rows):
    docs = data.select(data.PANEL)
    summary = Counter()
    detail = {}
    for i in range(256):
        first = rows[12 * i]
        doc = source.lookup(docs[first["record"]])
        items = portfolio(doc)
        corpus = []
        for v in items:
            with Image.open(BytesIO(source.picture(v))) as f:
                corpus.append((f.width, f.height, f.convert("RGBA").tobytes()))
        variants = {}
        for row in rows[12 * i : 12 * i + 3]:
            path = data.FOLDER / row["article"]
            assert sha(path) == row["article"] and row["example"] == 4 * i
            sheet = native.read(loads(path.read_bytes(), native)).cells
            variants[row["layout"]] = sheet
        indices = [j for j, g in enumerate(variants["intact"].cells) if g.digest in first["bank"]]
        assert len(indices) == len(corpus) and len(corpus) >= 2
        variants["tint"] = change(variants["intact"], indices[0])
        variants["damaged_caption"] = change(variants["intact"], indices[-1] - 1)
        for name, page in variants.items():
            cleaned = name == "damaged_caption"
            order = (
                list(reversed(corpus))
                if name == "reverse"
                else corpus[1:] + corpus[:1]
                if name == "substitute"
                else corpus
            )
            seq = (
                [j for j, g in enumerate(page.cells) if pixels(g) in corpus]
                if name == "reverse"
                else indices
            )
            assert len(seq) == len(corpus)
            shown = page.take(seq)
            if name != "tint":
                assert list(map(pixels, shown.cells)) == order
            fp = page.fingerprint, shown.fingerprint
            before = perf_counter()
            result = examine(native, source, page, shown)
            elapsed = perf_counter() - before
            metric = detail.setdefault(name, Counter())
            metric["calls"] += 1
            metric["seconds"] += elapsed
            metric[result["status"]] += 1
            if fp != (page.fingerprint, shown.fingerprint):
                summary["mutations"] += 1
            trusted = not cleaned and list(map(pixels, shown.cells)) == (
                list(reversed(corpus)) if name == "reverse" else corpus
            )
            if trusted and result["status"] != "identical":
                summary["missed"] += 1
            if not trusted and result["status"] == "identical":
                summary["false_approvals"] += 1
            if cleaned and result["status"] != "unverified":
                summary["altered_caption_approved"] += 1
            metric["slots"] += len(seq)
            if not cleaned:
                metric["entry_comparisons"] += len(result["slots"])
                if seq != [v["index"] for v in result["slots"]]:
                    summary["position_errors"] += 1
                else:
                    baseline = corpus[::-1] if name == "reverse" else corpus
                    for g, b, r in zip(shown.cells, baseline, result["slots"], strict=True):
                        metric["changed_rectangles"] += int(pixels(g) != b)
                        if r["identical"] != (pixels(g) == b):
                            summary["substitution_errors"] += 1
            detail_output = result["outputs"]
            if len(detail_output) != len(seq):
                summary["missing_output"] += 1
                continue
            for slot, cell in zip(detail_output, shown.cells, strict=True):
                got = pixels(cell)
                expected = (
                    []
                    if cleaned
                    else sorted(
                        CAPTIONS[v["stage"]]
                        for v, bytes_ in zip(items, corpus, strict=True)
                        if bytes_ == got
                    )
                )
                positions = [k for k in seq if pixels(page.cells[k]) == got]
                if sorted(slot["stages"]) != expected or positions != slot["input"]:
                    summary["wrong_link"] += 1
                metric["attributed"] += int(len(slot["stages"]) > 0)
                metric["multiple"] += int(len(slot["stages"]) > 1)
    return detail, summary


def prior(native, source):
    check = read(BASE / "browser.json")
    collection = {}
    for k, v in check["requests"].items():
        file = FOLDER / (k + ".ndjson")
        assert sha(file) == v["raw_hash"]
        events = file.read_bytes().splitlines()
        record = json.loads(events[-1])
        inp = record.get("article") or json.loads(events[0])["data"]
        page, answer = (
            native.read(loads(b64decode(x["eqg"]), native)).cells for x in [inp, record["output"]]
        )
        audit = examine(native, source, page, answer)
        collection[k] = dict(
            status=audit["status"],
            different=[a["index"] for a in audit["slots"] if not a["identical"]],
            links=[len(o["stages"]) for o in audit["outputs"]],
        )
    return collection


def main(result):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and not FILE.exists()
    assert sha(data.OUT / "result.json") == result and sha(BASE / "browser.json") == BROWSER
    _, _, rows = data.projections(SOURCE)
    signed = {
        str(f): sha(f)
        for f in [
            HERE / "plan.md",
            "research/check_stream_source_evidence.py",
            "radial/stream_source_evidence.py",
            "radial/stream_edition.py",
            "radial/stream_reading_room.py",
            data.panel.REPORT,
        ]
    }
    native = Joint(
        Alphabet.native(
            Spellings(Tiles.load()), StreamCodec.load(Path("models/glyph-stream/bytes.json"))
        )
    )
    with reader() as source:
        results, errors = same_editions(native, source, rows)
        index = ReadingRoom.extend(source, Path("."), INDEX)
        try:
            local = prior(native, index)
        finally:
            index.close()
    for k, v in local.items():
        b = k == "substitution"
        if v["status"] != ("changed" if b else "identical") or v["different"] != ([1149] if b else []):
            errors["browser_status"] += 1
        if v["links"] != ([0, 1] if b else [1, 1]):
            errors["browser_links"] += 1
    assert all(sha(f) == digest for f, digest in signed.items())
    write(
        FILE,
        dict(
            files=signed,
            dialogue_result=result,
            sources=SOURCE,
            interactive=INDEX,
            browser=BROWSER,
            checks=results,
            errors=dict(errors),
            enabled=not errors,
            examples=local,
            cost=receipt(cg, start),
        ),
    )
    print("terminal", sha(FILE), not errors, dict(errors), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
