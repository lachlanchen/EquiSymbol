"""Audit the artwork copied by the writer. An answer from the directory is not a free reply."""

from __future__ import annotations

import base64
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import struct
import sys
from time import perf_counter

import torch

from radial.stream_edition import CAPTIONS
from radial.stream_folio import Glyph, Folio
from research.glyph_law.inputs import bounds, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from .. import compile as assets, score as earlier
from ..complete import compare
from . import collect as c

RESULT = c.PUBLIC / "result.json"
GRADE = c.LOCAL / "grading.jsonl.gz"
ACTIONS = ("draw", "lift", "halt", "find", "break")


def integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def pixels(raw):
    w, h, encoded = raw
    assert integer(w) and integer(h) and w == h and w in (16, 32, 128)
    glyph = Glyph(w, h, base64.b64decode(encoded, validate=True))
    assert glyph.rgba[3::4] == b"\xff" * (w * h)
    assert glyph.rgba[::4] == glyph.rgba[1::4] == glyph.rgba[2::4]
    return glyph


def sequence_ids(seq, n):
    assert all(integer(i) and 0 <= i < n for i in seq)
    return seq


def index_of(ledger, arr):
    return [ledger[i].digest for i in sequence_ids(arr, len(ledger))]


def events(record, entries, draws):
    """Reconstruct each returned position from the action, before reading any gold."""
    text = record["input"]
    details = record["sheet"]
    images = {p["position"]: p for p in details["plates"]}
    sequence_ids(text, len(entries))
    glyphs = []
    lifted = []
    stops = []
    n_lifts = 0
    trace = record["events"]
    assert len(trace) <= 192
    for j, e in enumerate(trace):
        bits = e["binary32"]
        assert len(bits) == 5
        scores = struct.unpack("<5f", struct.pack("<5I", *bits))
        assert all(-float("inf") < x < float("inf") for x in scores)
        k = max(range(len(scores)), key=scores.__getitem__)
        act = e["action"]
        assert act == ACTIONS[k]
        where = sequence_ids(e["cells"], len(entries))
        if act == "lift":
            n_lifts += 1
            a = e["begin"] - 2
            b = e["end"] - 1
            assert integer(a) and integer(b) and 0 <= a < b <= len(text)
            assert e["origin"] == dict(section="question", first=a, stop=b)
            assert text[a:b] == where
            for z in range(a, b):
                if z in images:
                    drawing = images[z]
                    assert sha256(entries[text[z]].rgba[::4]).hexdigest() == drawing["raster"]
                    lifted.append(dict(event=j, cell=z - a, **drawing))
        else:
            assert not {"begin", "end", "origin"}.intersection(e)
            if act == "draw":
                assert len(where) == 1
                g = entries[where[0]]
                assert g.width == 16 and g.rgba[::4] in draws
            else:
                assert not where
                if act == "halt":
                    stops.append(j)
        glyphs.extend(where)
    assert record["lifted"] == lifted
    assert record["ledger"] == glyphs and len(glyphs) == record["size"] <= 4096
    if record["stop"] == "eos":
        assert stops == [len(trace) - 1]
    elif record["stop"] == "limit":
        assert not stops and len(trace) == 192
    else:
        assert record["stop"] == "width" and not stops and len(trace) < 192
    return lifted, n_lifts, Folio(tuple(entries[i] for i in glyphs)).fingerprint if glyphs else None


class Painter:
    def __init__(self, data):
        signature = read(assets.RECEIPT)["enumeration"]["table"]
        self.book = earlier.Book(data, signature)
        pack = json.loads(
            assets.ATLAS.read_bytes()
            .split(b'<script type="application/json" id="pack">')[1]
            .split(b"</script>")[0]
        )
        self.heads = [r["head"] for r in pack["book"]["rows"]]
        del pack
        table = bytes(reversed(range(256)))
        bank = data["bank"]
        self.draws = {bank[i : i + 256].translate(table) for i in range(0, len(bank), 256)}
        assert len(self.draws) == 37729
        self.columns = list(CAPTIONS.values())

    @lru_cache(maxsize=512)
    def typed(self, x):
        return earlier.cell_hash(self.book.original(x)).hex()

    def print_line(self, s):
        return list(map(self.typed, s))

    def expected(self, row, mode, question):
        if row is None or mode == "question":
            return list(question), [], None, False
        records = self.book.by_index[row]
        stages = [i for i, p in enumerate(records) if p is not None]
        raw = self.print_line(self.heads[row])
        plates = []
        for j, s in enumerate(stages):
            en, zh = self.columns[s]
            raw.extend(self.print_line("\n" + en + " / " + zh + " "))
            source = stages[(j + int(mode == "rotated")) % len(stages)]
            image = records[source]
            ref = self.book.refs[image]
            plates.append(
                dict(
                    position=len(raw),
                    stage=s,
                    imageStage=source,
                    ref=image,
                    png=ref["png"],
                    raster=ref["raster"],
                )
            )
            raw.append(self.book.drawing(image))
        return (
            raw + self.print_line("\n\n") + list(question),
            plates,
            row,
            mode == "rotated" and len(stages) > 1,
        )

    def atlas(self, source, raw, previous, extended):
        s = source["question"]
        inp = raw["inputs"]
        entries = tuple(map(pixels, raw["cells"]))
        assert len({g.digest for g in entries}) == len(entries)
        question = self.print_line(s)
        assert all(
            index_of(entries, inp[key]) == question
            for key in ("question", "characters", "naked", "bytes", "pieces")
        )
        assert c.contents(s) == [s, inp["byte_ids"], inp["merged_ids"]]
        first, complete = (raw["atlas"][k] for k in ("initial", "complete"))
        for x, result, kept in ((first, previous, "converted"), (complete, extended, "answer")):
            old = result[kept]
            assert all(x[k] == old[k] for k in ("position", "page", "slots", "returned", "wire"))
            assert x["routes"] == result["routes"] and old["stop"]
            visible = tuple(entries[i] for i in sequence_ids(x["view"], len(entries)))
            assert Folio(visible).fingerprint == old["question"]
            assert index_of(entries, x["reply"]) == old["cells"]
        assert first == complete
        return first, entries, question

    def compare(self, source, raw, previous, extended):
        picked, entries, query = self.atlas(source, raw, previous, extended)
        b = self.book
        place = picked["page"]
        gold = b.pages.get(source["question"][source["at"]])
        wanted = source["request"]
        requested = b.photos(gold, wanted)
        target = [b.drawing(v) for v in requested if v is not None]
        score = {}
        assert tuple(raw["runs"]) == c.MODES
        for name, r in raw["runs"].items():
            expected, plates, selected, rotation = self.expected(place, name, query)
            assert index_of(entries, r["input"]) == expected
            offset = len(expected) - len(query)
            assert r["offset"] == offset
            assert r["sheet"] == dict(
                plates=plates,
                row=selected,
                rotated=rotation,
                cells=r["input"][: offset - 2] if offset else [],
            )
            lifted, count, tag = events(r, entries, self.draws)
            actual = [b.drawing(p["ref"]) for p in lifted]
            common = Counter(target) & Counter(actual)
            n_correct = sum(common.values())
            score[name] = dict(
                natural=r["stop"] == "eos",
                stop=r["stop"],
                cells=r["size"],
                actions=len(r["events"]),
                lift_actions=count,
                illustrates=len(actual) > 0,
                uses=len(actual),
                unique=len(set(actual)),
                repeats=len(actual) - len(set(actual)),
                wrong=len(actual) - n_correct,
                missed=len(target) - n_correct,
                contains_correct=n_correct > 0,
                match=bool(target) and target == actual,
                exact=bool(target) and r["stop"] == "eos" and target == actual,
                drawings=actual,
                positions=[p["stage"] for p in lifted],
                fingerprint=tag,
                elapsed_ms=r["ms"]["total"],
            )
        vis = raw["runs"]["page"]["sheet"]["plates"]
        return dict(
            id=source["id"],
            lang=source["lang"],
            subject=picked["position"] == source["at"],
            row=place is not None and place == gold,
            plan=picked["slots"] == wanted,
            images=len(vis),
            available=bool(target),
            targets=target,
            entries=len(entries),
            unresolved=place is None,
            reference_unresolved=gold is None,
            changes_picture=score["page"]["drawings"] != score["rotated"]["drawings"],
            changes_slot=score["page"]["positions"] != score["rotated"]["positions"],
            changes_response=score["page"]["fingerprint"] != score["rotated"]["fingerprint"],
            runs=score,
        )


def summarize(rows):
    def count(options, keys):
        return {k: sum(r[k] for r in options) for k in keys.split()}

    summary = count(
        rows,
        "subject row plan available unresolved reference_unresolved changes_picture changes_slot changes_response",
    )
    summary.update(
        n=len(rows),
        single=sum(r["images"] == 1 for r in rows),
        several=sum(r["images"] > 1 for r in rows),
        requested=sum(len(r["targets"]) for r in rows),
    )
    for k in c.MODES:
        sub = [r["runs"][k] for r in rows]
        report = count(
            sub,
            "natural cells actions lift_actions illustrates uses unique repeats wrong missed contains_correct match exact",
        )
        report.update(
            stops=dict(Counter(r["stop"] for r in sub)), median_ms=median(r["elapsed_ms"] for r in sub)
        )
        assert report["exact"] <= report["match"] <= summary["available"]
        summary[k] = report
    return summary


def reload(pin):
    assert sha(c.FREEZE) == pin
    record = read(c.FREEZE)
    assert record["protocol"] == c.GOAL and record["bindings"] == c.bindings()
    assert record["requests"] == 32 and record["replies"] == 96 and record["cap"] == 192
    assert record["arms"] == list(c.MODES) and record["network"] == 0
    prior, layout, cases, panel = c.controls(record["layout"])
    assert layout["training"] == record["training"] and layout["model"] == record["model"]
    assert record["decision"] == layout["decision"] and record["panel"] == panel
    package = record["package"]
    assert package == read(c.PACKAGE) and sha(c.RAW) == record["outputs"]
    assert sha(c.WEB) == package["web"]["sha"] and sha(c.STANDALONE) == package["standalone"]["sha"]
    assert not package["provenance"]["fixture"] and package["provenance"]["pen"]["sha"] == sha(
        c.verify.BROWSER
    )
    assert all(sha(k) == v for k, v in package["code"].items())
    return record, prior, cases


def references(frozen):
    supplement, inventory, data, initial, items, panel = compare.releases(c.COMPLETE)
    assert supplement["panel"] == frozen["panel"] and initial["freeze"] == c.INITIAL
    assert inventory["first"] == sha(assets.RECEIPT)
    wanted = panel["en"] + panel["zh"]
    example = {}
    assert len(wanted) == len(set(wanted)) == 32
    for src, first, last in zip(
        items,
        load_rows(c.first.RAW, read(c.first.FREEZE)["outputs"]),
        load_rows(c.replay.RAW, supplement["outputs"]),
        strict=True,
    ):
        key = src["id"]
        assert key == first["id"] == last["id"]
        if key in wanted:
            example[key] = (src, first, last)
    return data, [example[k] for k in wanted]


def main(pin):
    t = perf_counter()
    torch.set_num_threads(1)
    budget = bounds(8, False)
    if RESULT.exists() or GRADE.exists():
        raise FileExistsError("Grades already exist")
    frozen, prior, cases = reload(pin)
    data, sources = references(frozen)
    painter = Painter(data)
    rows = []
    for item, (src, v, w), answer in zip(
        cases, sources, load_rows(c.RAW, frozen["outputs"]), strict=True
    ):
        assert src["id"] == answer["id"] == item["id"] and answer["lang"] == item["lang"] == src["lang"]
        assert item["question"] == src["question"]
        rows.append(painter.compare(src, answer, v, w))
    assert len(rows) == 32
    groups = {k: summarize([r for r in rows if r["lang"] == k]) for k in ("en", "zh")}
    total = summarize(rows)
    assert total["question"]["uses"] == 0
    assert all(g["n"] == 16 for g in groups.values())
    assert sha(c.FREEZE) == pin and sha(c.RAW) == frozen["outputs"]
    grade = save_rows(GRADE, rows)
    cost = receipt(budget, t)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            protocol=c.GOAL,
            freeze=pin,
            scorer=sha(Path(__file__)),
            prior=sha(assets.DIR / "score.py"),
            grade=grade,
            cost=cost,
            arms=list(c.MODES),
            model=frozen["model"],
            panel=frozen["panel"],
            eligible=prior["accepted"],
            checked=dict(
                question_routes=len(rows) * 4,
                atlas_decisions=len(rows) * 2,
                writer_replies=len(rows) * 3,
                drawing_addresses=sum(total[k]["uses"] for k in c.MODES),
                provenance_errors=0,
            ),
            groups=groups,
            total=total,
        ),
    )
    print("scored", sha(RESULT), {k: (total[k]["uses"], total[k]["exact"]) for k in c.MODES})


if __name__ == "__main__":
    main(*sys.argv[1:])
