"""Verify the actual source pixels and every outgoing mark. Keep arm labels masked."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import hmac
import secrets
import sys
from zipfile import ZipFile

import orjson
from PIL import Image
import pyarrow.parquet as pq
import torch

from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation import addresses as a, pen
from . import study as s, course, read, locate, reserve, emit
from .study import c

RULES = "67a1fd4bc8c31a6fddefb0f0a8099fbaad5c98f96b1a2e441c5335d6c7c7a240"
BLIND = "review.jsonl.gz"
JOIN = "mapping.jsonl.gz"
KEY = "key.bin"
DEMO = "intervention.jsonl.gz"


def rebuild(pictures):
    parts = list(s.rows(pictures, locate.CASES))
    indexed = {x["origin"]: x for x in parts}
    assert len(indexed) == len(parts)
    count = 0
    with ZipFile(s.file(pictures, locate.PHOTOS)) as archive:
        shots = pq.ParquetFile(c.check(s.SCREEN, s.IMAGES))
        for i, block in enumerate(shots.iter_batches(batch_size=1, use_threads=False)):
            if i not in indexed:
                continue
            meta = indexed[i]
            x = block.to_pylist()[0]
            assert x["source_available"] and c.digest(x["document_id"]) == meta["group"]
            src = x["image"]["bytes"]
            assert c.digest(src) == meta["original"]
            roi = archive.read(meta["photo"] + ".png")
            assert c.digest(roi) == meta["photo"]
            with Image.open(BytesIO(src)) as original, Image.open(BytesIO(roi)) as view:
                y = original.crop(meta["region"]["box"])
                assert (
                    y.mode == view.mode
                    and y.size == view.size
                    and y.tobytes() == view.tobytes()
                )
            count += 1
    assert count == len(parts)
    return count


def bind_sources(doc, rows):
    pictures = s.read("photos", doc["photos"])
    roster = s.read("reservation", doc["reservation"])
    assert pictures["reservation"] == doc["reservation"]
    cases = {}
    for panel, src, images, entries in read.offered(pictures, roster):
        available = list(s.rows(src, entries))
        assert reserve.donors(available) == {
            v["key"]: v["donor"] for v in available if v["donor"] is not None
        }
        with ZipFile(s.file(src, images)) as archive:
            for v in available:
                addr = panel, v["order"]
                assert addr not in cases
                photo = archive.read(v["photo"] + ".png")
                assert c.digest(photo) == v["photo"]
                if panel == "typeset":
                    assert reserve.parent.print_page(v["prompt"], "en") == photo
                cases[addr] = v
    assert len(cases) == len(rows)
    for x in rows:
        v = cases[x["panel"], x["order"]]
        assert all(v[k] == x[k] for k in ("photo", "group", "domain"))
    screenshots = rebuild(pictures)
    return cases, screenshots


def check_answer(arm, result, archive, palette, seen, vocabulary):
    row = result["actions"]
    assert 0 <= len(row) <= a.LIMIT and result["edited"] == 0
    assert result["stop"] == ("limit" if len(row) == a.LIMIT else "eos")
    code = result["packet"]
    if arm == "original":
        assert not code and all(0 < i < len(vocabulary) - 1 for i in row)
        assert (
            "".join(vocabulary[i] for i in row).replace("▁", " ").strip()
            == result["text"]
        )
        return
    if not row:
        assert not code and result["text"] == ""
        return
    blob = archive.read(code + ".eqr")
    assert sha256(blob).hexdigest() == code
    pair = PairedStrip.loads(blob)
    spell = []
    for i, x, y in zip(row, pair.original.cells, pair.reading.cells, strict=True):
        assert 2 <= i < len(palette.picture)
        for v in (x, y):
            actual = palette.picture[i]
            assert (v.width, v.height, v.rgba) == (
                actual.width,
                actual.height,
                actual.rgba,
            )
        spell.append(palette.names[i])
    assert "".join(spell) == result["text"]
    seen.add(code)


def structure(output, table, keys, occupied):
    seen = set()
    labels = emit.prior_labels()
    palette = a.Surface(table["grid"])
    replies = tuple(s.rows(output, emit.OUTPUT))
    totals = Counter()
    with ZipFile(s.file(output, emit.GLYPHS)) as archive:
        for i, (seq, x) in enumerate(zip(keys, replies, strict=True)):
            assert (
                i == x["index"]
                and seq == tuple(x["runs"])
                and set(x["answers"]) == set(s.SYSTEMS)
            )
            for arm, result in x["answers"].items():
                check_answer(arm, result, archive, palette, seen, labels)
                totals["choices"] += len(result["actions"]) + int(
                    result["stop"] == "eos"
                )
                totals["issued"] += 1
                totals["returned_streams"] += int(result["packet"] is not None)
                totals["cells"] += len(result["actions"]) * int(arm != "original")
        assert (
            len(seen)
            == len(archive.namelist())
            == len(set(archive.namelist()))
            == output["unique_packets"]
        )
    assert occupied == list(s.rows(output, "routes.jsonl.gz"))
    totals["repeat_uses"] = sum(q["writer"] is not None for q in occupied) - len(keys)
    return replies, totals


def guide(cases):
    taken = set()
    sample = []
    for panel, limit in (("screen", 16), ("typeset", 32)):
        current = 0
        for p, key in sorted(cases):
            if p != panel:
                continue
            x = cases[p, key]
            if x["group"] in taken:
                continue
            sample.append((p, key))
            taken.add(x["group"])
            current += 1
            if current == limit:
                break
    return sample


def mask(cases, occupied, replies, key):
    routes = {
        (x["panel"], x["order"]): x["writer"]
        for x in occupied
        if x["view"] == "picture"
    }
    cards = {}
    votes = []
    seen = Counter()
    for p, h in guide(cases):
        case = cases[p, h]
        pos = routes[p, h]
        seen[p] += 1
        for arm in s.SYSTEMS:
            ans = (
                replies[pos]["answers"][arm]
                if pos is not None
                else {"text": "", "stop": "unavailable"}
            )
            text = ans["text"].strip()
            msg = orjson.dumps([p, h, text])
            tag = hmac.new(key, msg, "sha256").hexdigest()[:20]
            obj = dict(id=tag, source=case["prompt"], reply=text)
            assert cards.setdefault(tag, obj) == obj
            votes.append(dict(panel=p, order=h, arm=arm, stop=ans["stop"], id=tag))
    return [cards[k] for k in sorted(cards)], votes, dict(seen)


@torch.no_grad()
def intervene(output, table):
    course_doc = s.read("course", output["course"])
    plan = c.read(s.file(course_doc, course.PARTS))
    rows = plan["calibration"][:32]
    assert rows == list(range(0, 32 * 1024, 1024))
    material = course.open_data(course_doc)[rows]
    keys = [x["clean"][: x["meta"][0]].tolist() for x in material]
    ink = a.Surface(table["grid"])

    def replace(i, j, cell):
        if j:
            return cell
        return ink.mark(2 + (ink.address(cell) - 1) % (len(ink.picture) - 2))

    src = emit.batch(keys, table, False, "cpu")
    outcome = {}
    ledger = []
    for arm in s.ARMS:
        m = emit.fetch(s.read(arm, output[arm]), arm, table)
        plain = pen.write(m, ink, src)
        changed = pen.write(m, ink, src, replace=replace)
        total = Counter(rows=len(rows))
        for k, left, right in zip(rows, plain, changed, strict=True):
            assert left.edited == 0
            ledger.append(
                dict(row=k, arm=arm, free=left.record(), changed=right.record())
            )
            if not left.actions:
                total["empty"] += 1
                assert left == right
                continue
            assert right.edited == 1 and right.actions[0] != left.actions[0]
            assert right.actions[0] == ink.address(
                replace(None, 0, ink.mark(left.actions[0]))
            )

            def suffix(v):
                return v.actions[1:] + ((a.STOP,) if v.stop == "eos" else ())

            total["edited"] += 1
            total["next_changed"] += int(suffix(left)[:1] != suffix(right)[:1])
            total["suffix_changed"] += int(suffix(left) != suffix(right))
        outcome[arm] = dict(total)
        del m
    return ledger, outcome


def main(pin):
    torch.set_num_threads(1)
    t, b = s.begin(
        "verification",
        *(
            s.R / (x + ".py")
            for x in (
                "verify",
                "emit",
                "read",
                "initialize",
                "course",
                "locate",
                "train",
                "reserve",
                "parity",
                "book",
            )
        ),
        s.E / "pen.py",
        s.E / "model.py",
        s.E / "reading.py",
        c.check(s.A / "evaluation.md", RULES),
        c.check(s.path("outputs"), pin),
    )
    output = s.read("outputs", pin)
    doc, table, rows, keys, occupied = emit.restore_inputs(output["inputs"])
    cases, real = bind_sources(doc, rows)
    replies, checks = structure(output, table, keys, occupied)
    assert checks["issued"] == output["unique_ready"] * len(s.SYSTEMS)
    key = secrets.token_bytes(32)
    cards, links, coverage = mask(cases, occupied, replies, key)
    replay, changes = intervene(output, table)
    files = {
        DEMO: c.rows(s.W / DEMO, replay),
        KEY: c.install(s.W / KEY, lambda stream: stream.write(key)),
        BLIND: c.rows(s.W / BLIND, cards),
        JOIN: c.rows(s.W / JOIN, links),
    }
    print("checked", dict(checks), coverage, len(cards), changes, flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        inputs=output["inputs"],
        files=files,
        checks=dict(checks),
        actual=real,
        screens_rebuilt=real,
        typeset_rebuilt=len(cases) - real,
        coverage=coverage,
        cards=len(cards),
        conditions=len(links),
        intervention=changes,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
