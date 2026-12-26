"""Reconstruct every submitted photograph, selected crop and word decision."""

import sys
from collections import Counter
from zipfile import ZipFile

from research.scan_alphabet import seal as original, capture as camera
from research.visual_dialogue import responses as paths

from . import study as s
from .study import p, c, prev

COMPACT = "0f2b8daf0348ddc42af9d100ea24bcf5ca9bfe0d93b63129521fa6aa7856b541"


def read(pin):
    closure = s.load("sealed", pin)
    return s.load("write", closure["write"])


def rows(write):
    return list(c.consume(s.W / "writer" / "answers.jsonl.gz", write["outputs"]))


def packets(write):
    return ZipFile(c.check(s.W / "writer" / "packets.zip", write["packets"]))


def fetch(z, seen, h, ext="eqg"):
    file = h + "." + ext
    b = z.read(file)
    assert c.digest(b) == h
    seen.add(file)
    return b


def compare(x, y):
    if original.serial(x) != original.serial(y):
        raise ValueError("Replay differs from saved record")


def first(z, seen, leaf, prompts, turns, old, tally):
    material = []
    assert old["camera"] == leaf.evidence() or original.serial(
        old["camera"]
    ) == original.serial(leaf.evidence())
    for (lang, short, long), turn in zip(prompts, turns, strict=True):
        assert lang == turn["language"]
        selected = turn["first"]
        assert set(selected) == {"short", "long"}
        for name, question in zip(("short", "long"), (short, long), strict=True):
            q = selected[name]
            wanted = p.reading.take(question).glyphs
            ask = p.reading.opaque(fetch(z, seen, q["question"]))
            assert ask == wanted and q["text"] == c.digest(question)
            if name == "short":
                j = old["prompts"].index(q["text"])
                assert old["questions"][j] == wanted.fingerprint
                earlier = old["outputs"][j]
                before = (earlier or {}).get("packet")
                assert before == q["packet"]
                tally["matched_prior"] += 1
            if q["packet"] is None:
                assert q["record"] is None and q["status"] == (
                    "unavailable" if leaf.status != "ready" else "unresolved"
                )
                continue
            record = q["record"]
            chosen = p.from_bytes(fetch(z, seen, q["packet"]))
            assert q["status"] == "complete" and leaf.status == "ready"
            info = record["search"]
            assert (
                info["resolved"]
                and info["ids"] == record["indices"]
                and record["scheme"] == "mass"
            )
            assert abs(record["answer_mass"] - info["mass"]) < 1e-12
            original_cells = p.Folio(tuple(x.original.anonymous() for x in leaf.items))
            selected_cells = original_cells.take(record["indices"])
            assert selected_cells == chosen.ink and record["count"] == len(
                selected_cells
            )
            assert chosen.ink.fingerprint == record["image"]
            tally[name + "_resolved"] += 1
        if selected["short"]["packet"] is None:
            assert turn["second"] == {}
        else:
            h = selected["short"]["packet"]
            material.append((lang, p.from_bytes(fetch(z, seen, h)), turn["second"]))
    return material


def response(z, seen, meta, prefix, lang):
    files = meta["files"]
    assert p.reading.opaque(fetch(z, seen, files["prefix.eqg"])) == prefix.ink
    assert files["prefix.eqg"] == c.digest(prefix.payload)
    data = {
        "record": meta["words"],
        "limit": p.CAP,
        "packet": files["words.eqg"],
        "marks": files["marks.eqg"],
    }
    used = set()
    words = paths.replay(z, data, used)
    seen.update(h + ".eqg" for h in used)
    question = p.reading.take(s.Q[lang])
    total = p.concatenate(prefix, words.displayed)
    assert (
        isinstance(meta["positions"], int)
        and 0 < meta["positions"] <= p.prompt.MAX_PREFIX
    )
    receipt, assets = p.Answer(
        prefix, question, words, meta["positions"], total
    ).export()
    compare(receipt, meta)
    for name, h in files.items():
        assert assets[name] == fetch(z, seen, h, name.split(".")[-1])
    return len(words.decisions)


def verify(write):
    historic = c.read(camera.output("compact"), COMPACT)
    c.verify(historic["bindings"])
    path = camera.folder("compact")
    c.verify({path / k: v for k, v in historic["files"].items()})
    past = c.consume(path / camera.RECORDS, historic["files"][camera.RECORDS])
    roster = prev.choose.pictures(s.source())
    tally = Counter()
    seen = set()
    with packets(write) as z:
        for (ref, image), row, old in zip(roster, rows(write), past, strict=True):
            assert ref["ordinal"] == row["ordinal"] == old["ordinal"] == tally["pages"]
            assert ref["png"] == row["source"]
            photo = image.convert("RGB")
            assert c.digest(p.png(photo)) == row["submitted"]
            leaf = original.reconstruct(photo, row["camera"], "compact")
            prompts = s.selection(row["ordinal"])
            for lang, packet, second in first(
                z, seen, leaf, prompts, row["turns"], old, tally
            ):
                assert set(second) == {"forward", "reverse", "shared"}
                reverse = p.Carrier.make(p.lexicon(), p.Folio(packet.ink.cells[::-1]))
                assert (packet.ink == reverse.ink) == second["shared"]
                if second["shared"]:
                    assert second["reverse"] == second["forward"]
                    tally["reused"] += 1
                for side, view in (("forward", packet), ("reverse", reverse)):
                    receipt = second[side]["meta"]
                    n = response(z, seen, receipt, view, lang)
                    tally[side] += 1
                    if side == "forward" or not second["shared"]:
                        tally["written"] += 1
                        tally["steps"] += n
                        tally["caps"] += int(receipt["words"]["stop"] == "cap")
            tally["pages"] += 1
        assert seen == set(z.namelist()) and len(seen) == write["unique_files"] == len(
            z.namelist()
        )
    assert tally["pages"] == 64 and tally["matched_prior"] == 128
    return tally


def main(pin):
    t = s.start("sealed")
    record = s.load("write", pin)
    counts = verify(record)
    s.publish(t, "sealed", pin, counts=counts, compact=COMPACT, write=pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
