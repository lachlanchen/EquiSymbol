"""Freeze picture pairs, donor rotation and sealed references before fitting."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML
from zipfile import ZipFile, ZipInfo

import orjson

from radial.stream_folio import png
from equisymbol.visual_dialogue import ink
from research.stream_shelf import reader
from . import common as c

PROGRAMS = (c.R / "reserve.py", "research/stream_shelf.py", "radial/stream_shelf.py")
PUBLIC = c.E / "panel.json"


def news(src, stats):
    dst = {"en": "zh", "zh": "en"}[src]
    path = c.W / "wmt22" / f"wmttest2022.{src}-{dst}.all.xml"
    root = XML.parse(c.check(path, c.NEWSPAPER[src])).getroot()
    assert root.get("id") == "wmttest2022"
    (general,) = root.findall("collection[@id='general']")
    assert len(general) == {"en": 181, "zh": 256}[src]
    for doc in general:
        assert doc.tag == "doc" and doc.get("origlang") == src
        (x,) = doc.findall("src")
        (y,) = doc.findall("ref[@translator='A']")
        assert x.get("lang") == src and y.get("lang") == dst
        items = []
        for left, right in zip(x.iter("seg"), y.iter("seg"), strict=True):
            assert left.get("id") == right.get("id") and len(left) == len(right) == 0
            unit = left.get("id")
            s = (left.text or "").strip()
            r = (right.text or "").strip()
            stats[src + "/examined"] += 1
            if (
                not r
                or not 8 <= len(s) <= 200
                or not re.search(r"[A-Za-z]" if src == "en" else r"[一-鿿]", s)
            ):
                continue
            if not ink.supported(s):
                stats[src + "/unsupported"] += 1
                continue
            rank = c.digest(f"visual-dialogue/22/{src}/{doc.get('id')}/{unit}")
            items.append((rank, unit, s, r))
        ident = f"wmt22/{src}/{doc.get('id')}"
        yield c.digest(ident), doc.get("domain"), sorted(items)
    assert stats[src + "/examined"] == {"en": 2037, "zh": 1875}[src]


def translations(stats):
    seen = set()
    for src in ("en", "zh"):
        dst = "zh" if src == "en" else "en"
        for family, domain, candidates in news(src, stats):
            for rank, unit, s, r in candidates:
                form = c.identity(s)
                if form in seen:
                    stats[src + "/duplicate"] += 1
                    continue
                seen.add(form)
                stats[src + "/admitted/" + domain] += 1
                yield (
                    dict(
                        task="wmt22",
                        subset=src + "-" + dst,
                        language=src,
                        genre=domain,
                        ordinal=unit,
                        id=rank,
                        family=family,
                        page=s,
                        question=c.TRANSLATE[dst],
                    ),
                    [r],
                )
                break
            else:
                stats[src + "/no_eligible_segment"] += 1


def reading():
    here = c.HOME / "answer-prediction/transfer"
    p = c.source("answer-prediction/transfer/sources.json")
    x = c.read(here / "inputs.json", p["inputs"])
    y = c.read(here / "targets.json", p["targets"])
    assert len(x) == len(y) == 256
    for doc, truth in zip(x, y, strict=True):
        assert (doc["id"], doc["key"]) == (truth["id"], truth["key"])
        lang = doc["key"][:2]
        page = doc["passage"]
        assert len(doc["questions"]) == 2
        for j, (q, sites) in enumerate(
            zip(doc["questions"], truth["targets"], strict=True)
        ):
            answers = sorted({page[i:k] for i, k in sites})
            assert answers and all(a.strip() for a in answers)
            yield (
                dict(
                    task="reading",
                    subset=doc["key"],
                    language=lang,
                    family=doc["id"],
                    id=c.digest(f"passage/{doc['id']}/{j}"),
                    slot=j,
                    page=page,
                    question=c.COPY[lang] + q,
                ),
                answers,
            )


def dictionaries():
    p = c.source("shelf/questions.json")
    records = c.read(c.HOME / "shelf/questions.json", p["private"])["test"]
    assert len(records) == 64
    with reader("test", pictures=False) as db:
        for i, (r, meta) in enumerate(
            zip(records, p["splits"]["test"]["cases"], strict=True)
        ):
            assert r["ordinal"] == i and r["family"] == meta["family"]
            head = db.lookup(r["head"])
            page = head.text()
            assert c.digest(page) == meta["page_sha"] and len(r["questions"]) == 2
            for j, (q, details) in enumerate(
                zip(r["questions"], meta["questions"], strict=True)
            ):
                assert c.digest(q["question"]) == details["question_sha"]
                assert c.digest(q["reference"]) == details["reference_sha"]
                (section,) = [s for s in head.sections if s["id"] == q["section"]]
                assert (
                    section["source"] == q["source"]
                    and q["reference"] == section["facts"][q["field"]]
                )
                yield (
                    dict(
                        task="book",
                        subset=r["group"],
                        language=q["language"],
                        family=r["family"],
                        id=c.digest(f"headword/{r['family']}/{j}"),
                        slot=j,
                        page=page,
                        question=q["question"],
                        named=q["source"],
                        head=c.identity(r["head"]),
                        donor_family=records[r["donor"]]["family"],
                    ),
                    [q["reference"]],
                )


def figures():
    for split in ("test", "validation"):
        f = split + ".jsonl"
        count = Counter()
        for j, line in enumerate(
            c.check(c.ML / f, c.RELATED[f]).read_bytes().splitlines()
        ):
            item = orjson.loads(line)
            if item["task"] not in ("chart", "science"):
                continue
            image = item["image"]
            assert image == item["group"] and re.fullmatch("[a-f0-9]{64}", image)
            c.check(c.ML / "images" / image, image)
            count[item["task"]] += 1
            yield (
                dict(
                    task=item["task"],
                    subset=split,
                    language="en",
                    family=image,
                    id=c.digest(f"figure/{split}/{j}/{image}"),
                    photo=image,
                    question=item["prompt"],
                ),
                [item["answer"]],
            )
        assert count == dict(chart=24, science=24)


def bind():
    b = {**c.common(), **c.pins(PROGRAMS)}
    for k in (
        "shelf/questions.json",
        "shelf/test.json",
        "answer-prediction/transfer/sources.json",
    ):
        b[str(c.BASE / k)] = c.PINS[k]
    for name in ("test.jsonl", "validation.jsonl"):
        b[str(c.ML / name)] = c.RELATED[name]
    for lang, other in (("en", "zh"), ("zh", "en")):
        b[str(c.W / "wmt22" / f"wmttest2022.{lang}-{other}.all.xml")] = c.NEWSPAPER[
            lang
        ]
    c.verify(b)
    return b


def donors(cases):
    banks = defaultdict(list)
    for r in cases:
        banks[r["task"], r["subset"]].append(r)
    for lane in banks.values():
        for i, r in enumerate(lane):
            cyclic = lane[i + 1 :] + lane[:i]
            donor = next(
                s
                for s in cyclic
                if s["family"] != r["family"]
                and s["page_rgb"] != r["page_rgb"]
                and s["family"] == r.get("donor_family", s["family"])
            )
            r.update(donor=donor["id"], replacement=donor["page_rgb"])


def assemble(out):
    stats = Counter()
    stored = set()
    cases = []
    answers = []
    with ZipFile(out / "panel.zip", "x") as z:

        def put(im):
            key = ink.visual_hash(im)
            if key not in stored:
                z.writestr(ZipInfo(key + ".png"), png(im))
                stored.add(key)
            return key

        current = raw = None
        for gen in (reading(), dictionaries(), translations(stats), figures()):
            for record, labels in gen:
                if record["family"] != current:
                    im = ink.snapshot(
                        record["page"]
                        if "page" in record
                        else (c.ML / "images" / record["photo"]).read_bytes()
                    )
                    current = record["family"]
                    raw = put(im)
                record["page_rgb"] = raw
                assert record["question"].strip()
                ask = ink.snapshot(
                    record["question"],
                    serif=True,
                    damage=1 + int(record["id"][:4], 16) % 31,
                )
                record["question_rgb"] = put(ask)
                cases.append(record)
                assert all(isinstance(v, str) and v.strip() for v in labels)
                answers.append(dict(id=record["id"], answers=labels))
            print("enrolled", len(cases), len(stored), flush=True)
    donors(cases)
    assert len(cases) == len({r["id"] for r in cases}) == len(answers)
    assert len({x["family"] for x in cases if x["task"] == "reading"}) == 256
    assert len({x["family"] for x in cases if x["task"] == "book"}) == 64
    c.rows(out / "panel.jsonl.gz", cases)
    c.rows(out / "references.jsonl.gz", answers)
    safe = [
        {
            k: v
            for k, v in r.items()
            if k
            not in (
                "select",
                "question",
                "page",
                "photo",
                "donor_family",
                "head",
                "named",
            )
        }
        for r in cases
    ]
    for pub, row in zip(safe, cases, strict=True):
        pub.update(ask_sha256=c.digest(row["question"]))
    return dict(
        tasks=Counter(r["task"] for r in cases),
        subsets=Counter(r["task"] + "/" + r["subset"] for r in cases),
        distinct_images=len(stored),
        news=stats,
        cases=safe,
        private={p.name: c.sha(p) for p in sorted(out.iterdir())},
    )


def main(pin):
    start = c.start()
    assert pin == c.RULE
    assert not PUBLIC.exists()
    c.W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=c.W) as stage:
        work = Path(stage)
        meta = assemble(work)
        bindings = bind()
        meta.update(bindings=bindings, cost=c.cost(start))
        for f in work.iterdir():
            if (c.W / f.name).exists():
                raise FileExistsError(f.name)
            f.replace(c.W / f.name)
        print(c.save(PUBLIC, meta), meta["tasks"], meta["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
