"""Recover every visible region, real answer and score vector before any development join."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
import math
import sys
from zipfile import ZipFile

from PIL import Image
import numpy as np
import torch

from radial.stream_folio import Folio, Glyph
from equisymbol.optics import press
from equisymbol.visible_reply import Carrier
from research.turn_memory import seal as early
from . import infer, study as s, papers
from .study import c

art = infer.article


def decode(raw, info, reader, printer, picture, limit, register):
    assert len(raw) == info["marks"]
    if not 1 <= len(raw) <= limit:
        assert info == dict(failure="length", marks=len(raw))
        return
    src = infer.render(raw, picture, printer)
    if src is None:
        assert picture and info == dict(failure="print", marks=len(raw))
        return
    if picture:
        assert reader(info["png"]) == src
        if info["failure"]:
            assert info["failure"].startswith("capture/") and not {
                "cuts",
                "n",
                "ink",
            }.intersection(info)
            return
        n = info["n"]
        assert 1 <= n <= (256 if limit == 256 else 4096)
        with Image.open(BytesIO(src)) as pic:
            assert pic.mode == "L" and pic.format == "PNG"
            cuts = early.matrix(reader(info["cuts"]), n, pic, register)
            atoms = Folio(
                tuple(
                    register[k] if k >= 0 else Glyph.from_image(pic.crop((x, y, r, b)))
                    for x, y, r, b, k, m in cuts
                )
            ).strip_labels()
    else:
        assert not info["failure"] and not {"cuts", "png"}.intersection(info)
        cuts = None
        atoms = src
        assert len(atoms) == len(raw)
    assert info["ink"] == art.visual.stamp(atoms) and len(atoms) == info["n"]
    return art.Reading(atoms, src, cuts)


def independent(scores, fields, valid, mask):
    if mask:
        return []
    ranked = {}
    for j, (v, f, ok) in enumerate(zip(scores, fields, valid, strict=True)):
        if not ok:
            continue
        if f not in ranked or v > ranked[f]["score"]:
            ranked[f] = dict(field=f, location=j, score=float(v))
    return sorted(ranked.values(), key=lambda r: (-r["score"], r["location"]))[:5]


def answer(item, doc, query, lookup, bank, register, tally):
    assert item["seconds"] > 0
    idx = item["slot"]
    v = doc.sources[idx]
    assert item["parent"] == doc.index.fields[idx] and query and v
    if item["error"]:
        assert (
            item["error"].startswith("call/")
            and "display" not in item
            and "text" not in item
        )
        tally["failures"] += 1
        return
    assert 0 < item["probability"] <= 1.00001
    assert 0 <= item["bank_mass"] <= 1.00001
    a = v.visual
    pic = None
    glyphs = None
    if v.cuts is None:
        glyphs = a
    else:
        with Image.open(BytesIO(v.original)) as x:
            pic = x.convert("RGBA")
    # The source field was checked against its observation length in decode().
    # The once-per-answer record carries a slot, not a duplicate page size.
    if "n" in item:
        assert item["n"] == len(a)
    count = early.pixels(
        dict(item, n=len(a)),
        lambda key: Carrier.receive(art.visual.lexicon(), lookup(key)),
        bank,
        register,
        glyphs,
        pic,
        v.cuts,
    )
    tally["answer_marks"] += count
    tally["delivered"] += 1
    tally[item["kind"]] += 1
    tally["unreadable"] += int(item["text"] is None)


def inspect(run, cfg, models, roster, press_en, register):
    tag = run["stage"]
    picture = run["mode"] == "camera"
    assert tag == infer.stem(run["mode"]) and run["roster"] == roster
    tally = Counter()
    fields = []
    bank = run["system"]["weights"]["bank"]
    seen = set()
    with ZipFile(s.file(run, tag + "/archive.zip")) as z:

        def raw(key):
            buf = z.read(key)
            assert c.digest(buf) == key
            seen.add(key)
            return buf

        data = s.rows(cfg, papers.path("dev"))
        for u, (src, g) in enumerate(
            zip(data, s.rows(run, tag + "/index.jsonl.gz"), strict=True)
        ):
            assert src["id"] == g["id"] and src["fields"] == g["fields"]
            keys = []
            sheets = []
            tally["articles"] += 1
            for (h, a, text), record in zip(
                src["locations"], g["regions"], strict=True
            ):
                r = record.copy()
                assert r.pop("parent") == h and r.pop("offset") == a
                keys.append(h)
                sheets.append(decode(text, r, raw, press_en, picture, 2048, register))
                tally["locations"] += 1
                tally["missing_regions"] += int(sheets[-1] is None)
                tally["marks"] += len(text)
                tally["observed_marks"] += r.get("n", 0)
            doc = art.Document(keys, sheets)
            rotation = infer.rotated([q["query"].get("ink") for q in g["queries"]])
            for q, r, other in zip(
                src["questions"], g["queries"], rotation, strict=True
            ):
                assert (q["key"], q["at"], other) == (r["key"], r["at"], r["other"])
                fields.append((src["id"], q["key"], q["at"]))
                tally["questions"] += 1
                tally["no_rotation"] += int(other is None)
                read = decode(
                    q["body"], r["query"], raw, press_en, picture, 256, register
                )
                tally["missing_queries"] += int(read is None)
                x = doc.features(read)
                expected = set()
                assert set(r["scores"]) == set(r["rank"]) == set(models)
                for name, net in models.items():
                    value = np.frombuffer(raw(r["scores"][name]), "<f4")
                    assert np.array_equal(value, art.classify(net, *x))
                    query = independent(value, keys, doc.index.valid, read is None)
                    assert query == r["rank"][name]
                    tally["vectors"] += 1
                    tally["similarities"] += len(value)
                    if query:
                        tally["assigned"] += 1
                        expected.add(str(query[0]["location"]))
                assert expected == set(r["calls"])
                for k, rep in r["calls"].items():
                    assert k == str(rep["slot"])
                    tally["asked"] += 1
                    answer(rep, doc, read, raw, bank, register, tally)
            if u % 10 == 0:
                print(tag, u, tally["questions"], tally["asked"], flush=True)
        assert (
            seen == set(z.namelist())
            and len(seen) == len(z.namelist()) == run["entries"]
        )
        assert sum(v.file_size for v in z.infolist()) == run["payload"]
    for k, v in run["profile"]["tally"].items():
        assert v == tally[k]
    for k, a in (
        ("answers", "failures"),
        ("locations", "missing_regions"),
        ("queries", "missing_queries"),
    ):
        assert tally[a] == sum(
            m for p, m in run["profile"]["failures"].items() if p.startswith(k + "/")
        )
    assert tally["questions"] == cfg["counts"]["dev"]["questions"]
    assert tally["delivered"] + tally["failures"] == tally["asked"]
    assert math.isfinite(run["profile"]["seconds"])
    return tally, fields


def main(glyph, camera):
    t, b = s.begin(
        "seal",
        *infer.dependencies(),
        s.R / "seal.py",
        "research/turn_memory/seal.py",
        "equisymbol/optics.py",
        *[s.path(infer.stem(q)) for q in s.MEDIA],
    )
    assert __debug__
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    pins = dict(glyph=glyph, camera=camera)
    jobs = {m: s.read(infer.stem(m), p) for m, p in pins.items()}
    for k in ("audits", "models", "roster", "system"):
        assert jobs["glyph"][k] == jobs["camera"][k]
    run = jobs["glyph"]
    models, roster = infer.models(run["models"])
    decision, (task, arm, _) = infer.select(run["audits"])
    system = run["system"]
    assert (decision, task, arm) == (system["selection"], system["task"], system["arm"])
    cfg = s.read("roster", roster)
    pr = infer.printing.Print("en")
    register = art.visual.paint(" ").cells + press().cells
    tally = {}
    for mode in s.MEDIA:
        tally[mode], rows = inspect(jobs[mode], cfg, models, roster, pr, register)
        if mode == "glyph":
            keys = rows
        else:
            assert rows == keys
    s.finish(
        "seal",
        t,
        b,
        roster=roster,
        runs=pins,
        order=c.digest(str(keys)),
        counts=tally,
        models=run["models"],
        system=system,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
