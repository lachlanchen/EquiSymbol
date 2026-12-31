"""Replay every proposed shape, original crop, response and prompt before joining reference answers."""

from collections import Counter
import sys
from zipfile import ZipFile
from transformers import AutoProcessor
from radial.stream_folio import Glyph
from equisymbol import draft_reader as eye, reading_switch as sw, setup_reader
from research.reading_field import fetch
from . import emit, study as s
from .study import c


def open_run(pin):
    large, wide = s.saved("8b", pin)
    small, light = s.saved("2b", large["parent"])
    assert large["camera"] == small["camera"] == small["parent"]
    ink, items = s.saved("ink", large["camera"])
    assert ink["media"] == s.MEDIA
    assert (ink["camera"], ink["grid"]) == (eye.HANDS, eye.GRID)
    assert large["model"]["selector"] == small["model"]["selector"]
    assert large["model"]["weights"] == small["model"]["weights"] == sw.LINES
    return {"8b": (large, wide), "2b": (small, light)}, items


def packet(z, seen, card):
    key = card["sha"]
    data = z.read(key)
    assert c.digest(data) == key
    val = sw.observe(data).marks
    assert val is not None and not val.corrections and sw.card(val) == card
    seen.add(key)
    return val


def verify_camera(rows, raw, items):
    by = {}
    seen = set()
    counts = Counter()
    with ZipFile(s.streams("ink")) as z:
        for (i, k, h), x in zip(s.assign(rows), items, strict=True):
            assert (i, k, h) == (x["index"], x["field"], x["source"]) and x["ns"] > 0
            y = x["draft"]
            by[i, k] = y
            if y is None:
                assert x["error"]
                counts["missing"] += 1
                continue
            photo = sw.observe(raw[h]).picture()
            ink = packet(z, seen, y["ink"])
            guess = packet(z, seen, y["proposal"])
            assert len(guess.ink) == len(ink.ink) == len(y["boxes"])
            assert eye.transcript(guess) == y["text"] and y["text"]
            assert all(guess.characters[pos] == " " for pos in y["spaces"])
            for box, g in zip(y["boxes"], ink.ink.cells, strict=True):
                a, b, d, e = box
                assert 0 <= a < d <= photo.width and 0 <= b < e <= photo.height
                assert g == Glyph.from_image(photo.crop(box))
            counts["locations"] += len(ink.ink)
            counts["frames"] += 1
            counts["unknown"] += len(guess.unidentified)
        assert set(z.namelist()) == seen and len(z.namelist()) == len(seen)
    return by, counts


def replay_prompt(proc, reply, mode, question, page, q, p):
    ids = reply["ids"]
    eos = ids[-1] in (151645, 151643)
    assert (
        (eos or len(ids) == 96)
        and len(ids) <= 96
        and not any(i in (151645, 151643) for i in ids[:-1])
    )
    text = proc.tokenizer.decode(
        ids[:-1] if eos else ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    assert text == (reply["text"] or "") and reply["stop"] == (
        "eos" if eos else "limit"
    )
    if mode in s.TYPES:
        images, turn = eye.prompt(
            "marks" if mode == "marks" else "both", question, page, q["text"], p["text"]
        )
    else:
        images, turn = sw.pack(question, page)
    details = reply["details"]
    render = proc.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)
    assert sw.tag(render.encode()) == details["prompt"]
    assert [list(im.size) for im in images] == details["image_sizes"] and len(
        images
    ) == details["images"]


def verify_response(size, entries, rows, raw, drafts):
    proc = AutoProcessor.from_pretrained(
        fetch.SOURCE if size == "8b" else setup_reader.base.ROOT, local_files_only=True
    )
    doc, answers = entries
    count = Counter()
    seen = set()
    direct = {}
    ns = Counter()
    with ZipFile(s.streams(size)) as z:
        for (i, k, j), x in zip(s.jobs(rows, size), answers, strict=True):
            assert (i, k, j) == (x["index"], x["method"], x["draft_page"])
            req, page = emit.obtain(rows[i], raw)
            assert (x["question"], x["page"]) == (c.digest(req), c.digest(page))
            assert x["ns"] > 0
            ns[k] += x["ns"]
            q, p = sw.observe(req), sw.observe(page)
            assert x["question_ink"] == (sw.tag(q.marks.payload) if q.marks else None)
            r = x["reply"]
            if r["answer"]:
                assert sw.spelling(packet(z, seen, r["answer"])) == r["text"]
            else:
                assert r["text"] is None
            if r["original"]:
                o = packet(z, seen, r["original"])
                if r["region"]:
                    assert len(o.ink) == len(r["region"])
                    for bound, g in zip(r["region"], o.ink.cells, strict=True):
                        assert g == Glyph.from_image(p.picture().crop(bound))
                else:
                    assert (
                        r["details"]["bank"] is not None
                        and r["original"] == r["answer"]
                    )
            if k == "switch":
                assert x["decision"] in ("scan", "lines", "rejected")
                assert r["engine"] == (
                    "native" if x["decision"] == "lines" else "general"
                )
                if r["engine"] == "general":
                    count["switch_changes"] += int(direct[i] != r["text"])
            if k == "general":
                direct[i] = r["text"]
            left, right = drafts.get((i, "q")), drafts.get((j, "page"))
            if k in s.TYPES:
                missing = any(not y or not y["text"].strip() for y in (left, right))
                if missing:
                    assert x["decision"] == ("no_draft" if k == "marks" else "fallback")
                    count["missing"] += 1
                else:
                    assert x["decision"] == k
            if r["engine"] == "general" and r["stop"] != "rejected":
                replay_prompt(proc, r, x["decision"], q, p, left, right)
                count["prompts"] += 1
            elif r["engine"] == "general":
                assert x["decision"] == "no_draft" and not r["answer"]
            else:
                assert r["stop"] == "complete" and k == "switch" and not r["ids"]
            count["responses"] += 1
        assert (
            set(z.namelist()) == seen and len(z.namelist()) == len(seen) == doc["keys"]
        )
    assert ns == doc["request_ns"]
    return count


def main(pin):
    t, b = s.begin(
        "closure",
        s.file("8b"),
        s.file("2b"),
        s.file("ink"),
        s.CODE,
        s.ROOT / "seal.py",
        s.ROOT / "emit.py",
    )
    results, items = open_run(pin)
    rows, raw = s.cases()
    drafts, ink = verify_camera(rows, raw, items)
    print(ink, flush=True)
    by = {k: verify_response(k, v, rows, raw, drafts) for k, v in results.items()}
    s.end("closure", t, b, ink=ink, replies=by, release=pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
