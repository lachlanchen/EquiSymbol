"""Replay every optical decision on CPU, then recover all glyphs and branch identities."""

from __future__ import annotations
import math
from collections import Counter
from zipfile import ZipFile
import sys
import torch
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol import ink_choice as ink, setup_reader, reading_switch as app
from research.named_drawings.study import money
from research.reading_switch import study as old, inputs
from research.reading_switch.seal import identity
from . import study as s, emit
from .study import c


def bank(receipt):
    assert set(receipt["files"]) == {
        "photo.jsonl.gz",
        "typed.jsonl.gz",
        "clock.jsonl.gz",
        "mixed.zip",
        "direct.zip",
    }
    c.verify({s.WORK / f: h for f, h in receipt["files"].items()})
    a, b, blocks = (
        list(c.consume(s.WORK / name, receipt["files"][name]))
        for name in ("photo.jsonl.gz", "typed.jsonl.gz", "clock.jsonl.gz")
    )
    assert (
        len(a) == receipt["queries"] == 3180
        and len(b) == receipt["typed"] == 768
        and receipt["warm"] == 12
    )
    return a, b, blocks


def timing(a, b, blocks):
    k = 12
    t = 0
    previous = None
    for block, order, ids in old.blocks():
        for pos, method in enumerate(order):
            item = blocks[t]
            assert (
                item["position"] == pos
                and item["block"] == block
                and item["method"] == method
                and item["order"] == ids
            )
            elapsed = 0
            for i in ids:
                row = a[k]
                assert (row["block"], row["index"], row["method"]) == (
                    block,
                    i,
                    method,
                ) and row["ns"] > 0
                elapsed += row["ns"]
                k += 1
            assert 0 < elapsed <= item["elapsed"]
            assert money(*item["boundary"]) == item["joules"]
            if previous:
                money(previous, item["boundary"][0])
            previous = item["boundary"][1]
            t += 1
    assert k == len(a) and len(blocks) == t
    assert [(r["index"], r["method"]) for r in b if r["ns"] > 0] == [
        (i, label) for i in range(256) for label in old.ARMS
    ]
    return {(r["index"], r["method"]): r for r in a[12:]}, {
        (r["index"], r["method"]): r for r in b
    }


def opening(value, archive, seen):
    if value is None:
        return None
    key = value["sha"]
    payload = archive.read(key)
    assert c.digest(payload) == key
    carrier = Carrier.receive(lexicon(), payload)
    assert app.card(carrier) == value and carrier.corrections == 0
    seen.add(key)
    return carrier


def glyphs(tokenizer, archive, seen, out, p, qn):
    answer, source = (opening(out[k], archive, seen) for k in ("answer", "original"))
    assert app.spelling(answer) == out["text"]
    if out["engine"] == "general":
        ids = out["ids"]
        assert 0 < len(ids) <= 96 and set(ids[:-1]).isdisjoint((151645, 151643))
        eos = ids[-1] in (151645, 151643)
        assert out["stop"] == ("eos" if eos else "limit") and (eos or len(ids) == 96)
        pieces = ids[:-1] if eos else ids
        text = tokenizer.decode(
            pieces, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        assert (
            (text or None) == out["text"]
            and source is None
            and not out["region"]
            and out["span"] is None
        )
        assert out["details"]["images"] == (
            2 if isinstance(qn, bytes) or "<|" in qn else 1
        )
        return "companion"
    assert out["engine"] == "native" and not out["ids"]
    if out["stop"] == "rejected":
        assert (
            not source and not answer and out["details"]["reason"] in app.CAMERA_LIMITS
        )
        return "rejected"
    assert (
        out["stop"] == "complete"
        and source
        and answer
        and math.isfinite(out["details"]["probability"])
    )
    if out["span"] is None:
        assert out["answer"] == out["original"] and not out["region"]
        return "bank"
    lo, hi = out["span"]
    assert 0 <= lo < hi <= 4096 and hi - lo == len(source.ink) == len(answer.ink)
    if p.marks is not None:
        assert not out["region"] and tuple(source.ink.cells) == tuple(
            p.marks.ink.cells[lo:hi]
        )
        return "stream"
    pic = p.source
    for cell, box in zip(source.ink.cells, out["region"], strict=True):
        x, y, u, v = box
        assert (
            0 <= x < u <= pic.width
            and 0 <= y < v <= pic.height
            and (u - x, v - y) == (cell.width, cell.height)
        )
        assert pic.crop(box).convert("RGBA").tobytes() == cell.rgba
    return "rectangle"


def agent(logit, native, direct):
    if logit > 0:
        return ("general-marks" if direct else "scan"), "general"
    if not direct and native["stop"] == "rejected":
        return "rejected", "general"
    return ("marks" if direct else "lines"), "native"


@torch.inference_mode()
def verify(model, control, tokenizer, rows, media, by, archive, count, warm):
    direct = media is None
    if not direct:
        assert [(r["index"], r["method"]) for r in warm] == [
            (next(i for i, u in enumerate(rows) if u["family"] == f), a)
            for f in old.GROUPS
            for a in old.ARMS
        ]
    choices = Counter()
    kinds = Counter()
    diff = Counter(records=0, cpu_choice=0, warmup=0)
    seen = set()
    delta = 0.0
    diagnostics = []
    for i, row in enumerate(rows):
        p = app.observe(row["passage"] if direct else media[row["page"]])
        q = app.observe(row["question"])
        code = None if q.marks is None else app.tag(q.marks.payload)
        photo = p.picture() if direct else p.source
        score = model.measure(photo)
        if not direct:
            raw = control.measure(photo)
            plane = torch.from_numpy(ink.planes(photo)[0])[None, None].float() / 255
            relative = control(plane).item()
            assert all(map(math.isfinite, (raw, relative)))
            diagnostics.append(dict(index=i, labels=raw, relative=relative))
        sample = {x["method"]: x for x in warm if x["index"] == i}
        roster = {a: by[i, a] for a in old.ARMS}
        for pack in [sample, roster] if sample else [roster]:
            for a in old.ARMS:
                r = pack[a]
                assert r["question_ink"] == code
                if direct:
                    assert r["page"] == app.tag(p.marks.payload)
                out = r["reply"]
                kinds[glyphs(tokenizer, archive, seen, out, p, row["question"])] += 1
                if a == "switch":
                    assert math.isfinite(r["logit"])
                    method, which = agent(r["logit"], pack["native"]["reply"], direct)
                    assert method == r["decision"] and out["engine"] == which
                    delta = max(delta, abs(score - r["logit"]))
                    diff["cpu_choice"] += int((score > 0) != (r["logit"] > 0))
                    diff["records"] += int(
                        identity(out) != identity(pack[which]["reply"])
                    )
                    if pack is roster:
                        choices[method] += 1
                else:
                    assert (
                        r["decision"] == "fixed"
                        and r["logit"] is None
                        and out["engine"] == a
                    )
                if pack is sample:
                    diff["warmup"] += int(identity(out) != identity(roster[a]["reply"]))
    assert len(archive.namelist()) == count and seen == set(archive.namelist())
    return dict(
        choices=choices,
        checks=kinds,
        differences=diff,
        cpu_detector_max_abs=delta,
        packets=len(seen),
    ), diagnostics


def main(pin):
    from transformers import AutoTokenizer

    t, b = s.begin(
        "seal",
        s.ROOT / "seal.py",
        s.ROOT / "emit.py",
        old.ROOT / "seal.py",
        s.NET,
        c.check(s.file("emit"), pin),
    )
    r = s.read("emit", pin)
    fit = s.read("fit", r["fit"])
    assert r["source"] == s.SOURCE
    docs, raw = inputs.locked(s.SOURCE)
    a, d, blocks = bank(r)
    by, typed = timing(a, d, blocks)
    setup_reader.verify(setup_reader.base.ROOT)
    tok = AutoTokenizer.from_pretrained(setup_reader.base.ROOT, local_files_only=True)
    primary, control, direct = (
        ink.restore(k, fit["sha"][k], "cpu") for k in ("photo", "labels", "direct")
    )
    with ZipFile(s.WORK / "mixed.zip") as z:
        m, scores = verify(
            primary, control, tok, docs, raw, by, z, r["packets"][0], a[:12]
        )
    with ZipFile(s.WORK / "direct.zip") as z:
        u, unused = verify(
            direct, None, tok, emit.typed(docs), None, typed, z, r["packets"][1], []
        )
    assert len(scores) == 1056 and not unused
    diagnostics = c.rows(s.WORK / "controls.jsonl.gz", scores)
    assert c.cost(t)["wall_s"] < 1800
    s.end("seal", t, b, emission=pin, photo=m, direct=u, controls=diagnostics)


if __name__ == "__main__":
    main(*sys.argv[1:])
