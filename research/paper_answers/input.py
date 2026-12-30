"""Use the frozen whole-paper observations, never the publisher's structured text."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import numpy as np
from PIL import Image
from radial.stream_folio import png, Glyph, Folio
from equisymbol import article, paper_reader, line_capture
from research.printed_lines import seal, sources
from . import study as s
from .study import c

LEDGER = "plans.jsonl.gz"
FILES = "views.zip"


def build(group, block, first):
    assert len({r["id"] for r in block}) == len(block) >= 2
    serial = first
    for i, doc in enumerate(block):
        other = block[(i + 1) % len(block)]
        tests = []
        assert other["queries"] and doc["queries"]
        for j, q in enumerate(doc["queries"]):
            donor = other["queries"][j % len(other["queries"])]
            arms = {}
            for name in s.ARMS:
                parent, entry = (other, donor) if name == "other" else (doc, q)
                fields = entry["fields"][: 1 if name == "one" else 5]
                assert len({x["location"] for x in fields}) == len(fields)
                arms[name] = dict(
                    paper=parent["id"],
                    index=entry["at"],
                    symbols=name != "images",
                    fields=fields if q["source"] else [],
                )
            rotate = serial % len(s.ARMS)
            tests.append(
                dict(
                    key=q["key"],
                    serial=serial,
                    at=j,
                    source=q["source"],
                    arms=arms,
                    order=list(s.ARMS[rotate:] + s.ARMS[:rotate]),
                )
            )
            serial += 1
        yield dict(group=group, paper=doc["id"], ordinal=i, calls=tests)


def collect(case, pdf, prompts, sample, bank, add):
    assert case["id"] == sample["id"] and len(prompts) == sample["count"]
    if sample["error"]:
        assert not sample["regions"] and not sample["requests"]
    else:
        assert len(sample["requests"]) == len(prompts)
    wanted = set()
    qs = []
    for i, q in enumerate(prompts):
        assert q["at"] == i
        rec = dict(key=q["key"], at=i, source=None, fields=[])
        qs.append(rec)
        if sample["error"]:
            continue
        logged = sample["requests"][i]
        assert logged["key"] == q["key"]
        if logged["error"]:
            continue
        v = paper_reader._same_line(q["body"])
        data = article.capture(v, limit=256)
        assert data.cuts is None and article.visual.stamp(data.visual) == logged["ink"]
        match = logged["arms"]["match"]
        locations = [r["location"] for r in match["order"][:5]]
        assert [x["segment"] for x in match["packet"]["hits"]] == locations
        if not locations:
            continue
        rec["source"] = dict(question=v, ink=logged["ink"])
        wanted.update(locations)
        rec["fields"] = [dict(location=k) for k in locations]
    regs = {}
    if wanted:
        meta = {"sheets": []}
        idx = 0
        for (loc, im), r in zip(
            paper_reader._panels(pdf.read_bytes(), 1, None, meta, {}),
            sample["regions"],
            strict=True,
        ):
            k = loc.field
            assert (
                k == idx == r["field"]
                and loc.page == r["page"]
                and list(loc.rectangle) == r["rectangle"]
            )
            idx += 1
            if k not in wanted:
                continue
            assert r["error"] is None
            bit = png(im)
            cuts = bank.read(r["cuts"])
            assert add(bit) == r["png"] and add(cuts, True) == r["cuts"]
            regs[k] = dict(
                parent=k,
                png=r["png"],
                ink=r["ink"],
                cuts=r["cuts"],
                n=r["marks"],
                page=r["page"],
                rectangle=r["rectangle"],
            )
        assert meta["sheets"] == sample["meta"]["sheets"] and set(regs) == wanted
    for q in qs:
        for field in q["fields"]:
            field["source"] = regs[field["location"]]
    return dict(id=case["id"], queries=qs)


class Pages:
    def __init__(self, z):
        self.bank = line_capture.symbols()[0]
        self.z = z
        self.view = lru_cache(maxsize=32)(self.restore)

    def get(self, key):
        data = self.z.read(key)
        assert c.digest(data) == key
        return data

    def restore(self, pic, raw, n):
        with Image.open(BytesIO(self.get(pic))) as im:
            im.load()
            assert im.format == "PNG" and im.mode in ("L", "RGB", "RGBA")
            grid = seal.matrix(self.get(raw), n, im, self.bank, True)
            visual = Folio(
                tuple(
                    self.bank[k] if k >= 0 else Glyph.from_image(im.crop((x, y, r, b)))
                    for x, y, r, b, k, _ in grid
                )
            )
            return article.Reading(visual, im.copy(), np.asarray(grid, dtype="<i4"))

    def __call__(self, ref):
        if "question" in ref:
            data = article.capture(ref["question"], limit=256)
        else:
            data = self.view(ref["png"], ref["cuts"], ref["n"])
        assert article.visual.stamp(data.visual) == ref["ink"]
        return data


def inputs(pin):
    result = s.read("sources", pin)
    assert result["paper"] == s.PAPER and result["seal"] == s.SOURCE
    data = list(s.rows(result, LEDGER))
    assert len(data) == 88 and len({x["paper"] for x in data}) == 88
    assert [d["serial"] for v in data for d in v["calls"]] == list(range(s.TOTAL))
    return data, s.file(result, FILES)


def main(pin):
    assert pin == s.PAPER
    t, b = s.begin(
        "sources",
        c.check(s.paper.path("check"), pin),
        c.check(s.paper.path("seal"), s.SOURCE),
        "research/printed_lines/seal.py",
        "research/printed_lines/sources.py",
        "research/printed_lines/study.py",
        "equisymbol/article.py",
        "equisymbol/paper_reader.py",
        "equisymbol/line_capture.py",
        "equisymbol/paper_search.py",
    )
    check = s.paper.read("check", pin)
    assert check["verified"] and check["counts"]["questions"] == s.TOTAL
    original = s.paper.read("seal", s.SOURCE)
    groups = []
    counts = Counter()
    seen = set()

    def store(f):
        with ZipFile(f, "w", allowZip64=True) as z:

            def add(blob, small=False):
                key = c.digest(blob)
                if key not in seen:
                    z.writestr(
                        ZipInfo(key),
                        blob,
                        compress_type=ZIP_DEFLATED if small else None,
                    )
                    seen.add(key)
                return key

            serial = 0
            for group, size in s.SPLITS.items():
                key, table, media = sources.stage("lines", group)
                doc = s.paper.read(key, original["freezes"][key])
                assert (
                    doc["group"] == group
                    and doc["arm"] == "lines"
                    and doc["downloads"] == original["downloads"]
                )
                b.update(c.pins([s.paper.path(key)]))
                records = []
                with ZipFile(s.paper.file(doc, media)) as book:
                    for (case, pdf, qs), row in zip(
                        sources.records(doc["downloads"], group),
                        s.paper.rows(doc, table),
                        strict=True,
                    ):
                        records.append(collect(case, pdf, qs, row, book, add))
                        if len(records) % 8 == 0:
                            print(group, len(records), len(seen), flush=True)
                assert (
                    len(records) == 44
                    and sum(len(r["queries"]) for r in records) == size
                )
                groups.extend(build(group, records, serial))
                serial += size

    h = c.install(s.W / FILES, store)
    with ZipFile(s.W / FILES) as archive:
        assert sorted(archive.namelist()) == sorted(seen)
        read = Pages(archive)
        for r in groups:
            for call in r["calls"]:
                counts[r["group"] + "/total"] += 1
                if call["source"]:
                    read(call["source"])
                for name, e in call["arms"].items():
                    counts[r["group"] + "/" + name] += int(bool(e["fields"]))
                    for loc in e["fields"]:
                        read(loc["source"])
    refs = {FILES: h, LEDGER: c.rows(s.W / LEDGER, groups)}
    assert (s.W / FILES).stat().st_size < 3 << 30
    s.finish(
        "sources",
        t,
        b,
        files=refs,
        seal=s.SOURCE,
        paper=pin,
        counts=dict(counts),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
