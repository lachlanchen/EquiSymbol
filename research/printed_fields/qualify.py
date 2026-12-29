"""Reproduce the page ranks, question pixels, teaching masks and addresses."""

from collections import defaultdict
from hashlib import sha256
from zipfile import ZipFile
from itertools import groupby
import re
import sys

import numpy as np
from radial.stream_folio import png
from equisymbol.document_eye import library, pages
from . import study as f, reserve as r
from .study import c


def select(k, data, seen, old):
    by_page = defaultdict(list)
    for row in data:
        if row["page"] in old or row["word"] in seen:
            continue
        if k == "ayto" and not row["tag"]:
            continue
        by_page[row["page"]].append(row)

    def rank(item):
        return sha256(f"PairedInk1/{k}/{item}".encode()).digest()

    pairs = []
    for page in sorted(by_page, key=rank):
        group = sorted(by_page[page], key=lambda x: rank(f"{page}/" + x["word"]))
        if k == "ayto":
            if len(set(row["code"] for row in group)) < 2:
                continue
            picks = [
                group[0],
                next(row for row in group if row["code"] != group[0]["code"]),
            ]
        else:
            picks = group[:1]
        pairs.append(picks)
    return pairs


def check_inputs(questions, pageset, source):
    i = 0
    with ZipFile(f.private(source, f.VIEWS)) as z:
        for item in pageset:
            j, word, k, seq = item["id"], item["word"], item["key"], item["cluster"]
            assert re.fullmatch("[a-z]{5,16}", word)
            tasks = [("entry", word)]
            if k == "ayto":
                tasks.append(("date", r.QUESTIONS[seq % 2].format(word)))
            for task, question in tasks:
                for face, damage in (("normal", 0), ("other", seq % 26 + 1)):
                    rec = questions[i]
                    p = r.render(question, damage)
                    buf = z.read(rec["sha"] + ".png")
                    assert png(p) == buf and rec == dict(
                        id=j,
                        i=i,
                        edition=k,
                        task=task,
                        question=question,
                        damage=damage,
                        face=face,
                        sha=c.digest(buf),
                        rgb=pages.identity(p),
                    )
                    i += 1
        assert len(z.namelist()) == len({x["sha"] for x in questions})
    assert i == len(questions)


def main(pin):
    t, bind = f.begin(
        "admission", f.R / "qualify.py", f.path("sources"), f.R / "reserve.py"
    )
    data = f.get("sources", pin)
    base, extra = f.history()
    old, seen = r.old_pages(base, extra)
    known = set(seen)
    selected = f.rows(data, f.FAMILIES)
    fit = f.rows(data, f.TRAIN)
    questions = f.rows(data, f.INPUTS)
    check_inputs(questions, selected, data)
    it = iter(selected)
    training = []
    records = {}
    first = []
    i = 0
    for k in f.NAMES:
        book = data["books"][k]
        c.check(f.pdf(k), book["pdf"])
        c.check(r.records(k), book["editorial"])
        rows = list(r.examples(k, extra))
        assert len({x["word"] for x in rows}) == len(rows)
        pairs = select(k, rows, known, old[k])
        assert len(pairs) == book["candidates"]
        cases = []
        for group, pair in enumerate(pairs[: 64 if k == "ayto" else 80]):
            for pos, item in enumerate(pair):
                labeled = dict(item, id=i, cluster=group, position=pos)
                assert labeled == next(it)
                assert labeled["word"] not in known
                known.add(labeled["word"])
                cases.append(labeled)
                i += 1
        assert len(cases) == book["held"]
        training.extend(row for row in rows if row["page"] in old[k])
        for name, blob in r.sample(k, cases):
            assert f.private(data, name).read_bytes() == blob
            first.append(name)
        counts = dict(pages=0, headers=0, tags=0)
        with library.pdf(library.source(f.pdf(k))) as doc:
            for no, group in groupby(cases, key=lambda rec: rec["page"]):
                sheet = library.render(doc, no - 1)
                counts["pages"] += 1
                for row in group:
                    for slot, label in (("box", "headers"), ("tag", "tags")):
                        if not row[slot]:
                            continue
                        crop = sheet.crop(r.page_record(sheet, row, slot)).convert("L")
                        assert np.count_nonzero(np.asarray(crop) < 182) >= 4
                        counts[label] += 1
        assert counts["pages"] == book["held_pages"]
        assert counts["tags"] == (len(cases) if k == "ayto" else 0)
        records[k] = counts
        print(k, counts, flush=True)
    held = {x["word"] for x in selected}
    assert next(it, None) is None and len(held) == i and not held.intersection(seen)
    assert [row for row in training if row["word"] not in held] == fit
    assert not {(x["key"], x["page"]) for x in fit} & {
        (x["key"], x["page"]) for x in selected
    }
    assert data["questions"] == len(questions) and len(first) == 6
    f.publish(
        "admission",
        t,
        bind,
        sources=pin,
        verified=records,
        teaching=len(fit),
        questions=len(questions),
        first=first,
        distinct=len(held),
        qualified=data["qualified"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
