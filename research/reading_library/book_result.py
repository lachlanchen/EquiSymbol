"""Authenticate all returned surfaces before the key to any authored question."""

from collections import Counter
from statistics import fmean
import sys
import unicodedata
from zipfile import ZipFile

from research.reading_glance import seal
from . import study as b, editions as ed, desk, questions, whole, write
from .study import c
from equisymbol.document_eye import index as ix

LEDGER = "book-reading-grades.gz"


def canonical(t):
    raw = unicodedata.normalize("NFKC", t).casefold()
    return "".join(
        k
        for j, k in enumerate(raw)
        if not k.isspace()
        and (
            not unicodedata.category(k).startswith("P")
            or (
                k in ".,:/"
                and 0 < j < len(raw) - 1
                and raw[j - 1].isdecimal()
                and raw[j + 1].isdecimal()
            )
            or (k == "-" and j + 1 < len(raw) and raw[j + 1].isdecimal())
        )
    )


def correct(answer, keys):
    text = canonical(answer["text"] or "")
    return bool(
        text
        and answer["stop"] in ("stop", "close")
        and answer["valid"]
        and text in {canonical(x) for x in keys}
    )


def rank_grade(r, n, truth):
    assert set(r["rank"]) == set(r["ties"]) == set(ix.METHODS)
    ranks = {}
    for k, v in r["rank"].items():
        assert sorted(v) == list(range(1, n + 1)) and 1 <= r["ties"][k] <= n
        ranks[k] = v.index(truth) + 1
    return dict(
        index=r["index"],
        kind=r["kind"],
        edition=r["edition"],
        rank=ranks,
        ties=r["ties"],
        first=r["rank"]["full"][0],
        address=truth,
    )


def summarize(rows):
    assert len(rows) > 0 and len({r["kind"] for r in rows}) == 1
    out = dict(n=len(rows), retrieval={})
    for k in ix.METHODS:
        places = [r["rank"][k] for r in rows]
        out["retrieval"][k] = dict(
            top1=places.count(1),
            top5=sum(z <= 5 for z in places),
            top10=sum(z <= 10 for z in places),
            mrr=fmean(1 / z for z in places),
            top_ties=sum(r["ties"][k] > 1 for r in rows),
        )
    if rows[0]["kind"] == "question":
        out["reading"] = {
            k: dict(
                valid=sum(r[k]["valid"] for r in rows),
                exact=sum(r[k]["exact"] for r in rows),
            )
            for k in ("chosen", "specified", "other")
        }
        out["joint"] = sum(
            r["chosen"]["exact"] and r["rank"]["full"] == 1 for r in rows
        )
        out["wrong_page_exact"] = out["reading"]["chosen"]["exact"] - out["joint"]
        out["conditional"] = [out["joint"], out["retrieval"]["full"]["top1"]]
        out["specified_only"] = sum(
            r["specified"]["exact"] and not r["other"]["exact"] for r in rows
        )
        out["other_only"] = sum(
            r["other"]["exact"] and not r["specified"]["exact"] for r in rows
        )
    return out


def replay(pin):
    saved = b.read("book-write", pin)
    index, units, cases, table = desk.source(saved["books"])
    rows = list(b.rows(saved, desk.RESULTS))
    expected = set()
    counts = Counter()
    assert len(rows) == 72
    with ZipFile(b.file(saved, desk.PICTURES)) as archive:
        for i, r in enumerate(rows):
            u = units[i]
            key = u["edition"]
            hit = table[i]
            assert (
                r["index"] == i == u["i"]
                and r["edition"] == key == hit["edition"]
                and r["ink"] == u["ink"]
            )
            pages = desk.addresses(i, cases, hit["rank"]["full"][0])
            assert r["logical"] == pages and {str(k) for k in pages.values()} == set(
                r["physical"]
            )
            counts["logical"] += len(pages)
            for name, x in r["physical"].items():
                p = x["record"]
                assert name == str(x["page"]) and p["view"] == x["source"]
                assert (
                    p["budget"] == 2560
                    and p["writer"] == "ink"
                    and p["question"] == hit["question"]
                )
                if int(name) == pages["chosen"]:
                    assert p["view"] == hit["selected"]
                stem = f"{i}/{name}/"
                assets = {k: archive.read(stem + k) for k in write.CORE}
                expected.update(stem + k for k in assets)
                counts["decisions"] += seal.replay(p, assets)
                counts["physical"] += 1
                counts["glyphs"] += p["answer"]["size"]
        assert set(archive.namelist()) == expected and len(expected) == len(
            archive.namelist()
        )
    assert counts["logical"] == 216 and counts["physical"] == saved["physical"]
    return index, rows, dict(counts)


def main(pin):
    tick, bound = ed.begin(
        "book-result",
        b.R / "book_result.py",
        b.R / "whole.py",
        b.R / "questions.py",
        b.R / "desk.py",
        b.R / "write.py",
        "research/reading_glance/seal.py",
        b.path("book-write"),
        b.path("books"),
        b.path("questions"),
        b.path("editions"),
    )
    index, answers, measured = replay(pin)
    prompts = b.read("questions", index["questions"])
    editions = b.read("editions", prompts["editions"])
    headers = list(b.rows(editions, ed.HEADINGS))
    labels = list(b.rows(prompts, questions.KEY))
    grades = []
    for item in b.rows(index, whole.LISTS):
        i = item["index"]
        key = item["edition"]
        test = item["kind"] == "question"
        address = labels[i] if test else headers[i]
        assert address["edition"] == key
        row = rank_grade(item, editions["books"][key]["pages"], address["page"])
        if test:
            r = answers[i]
            assert (
                r["logical"]["specified"] == labels[i]["page"] and labels[i]["i"] == i
            )
            for k, page in r["logical"].items():
                answer = r["physical"][str(page)]["record"]["answer"]
                row[k] = dict(
                    valid=answer["valid"], exact=correct(answer, labels[i]["answers"])
                )
        grades.append(row)
    assert len(grades) == 456 == len({(r["kind"], r["index"]) for r in grades})
    files = {LEDGER: c.rows(b.W / LEDGER, grades)}
    by_kind = {}
    for kind in ("entry", "question"):
        chosen = [r for r in grades if r["kind"] == kind]
        sets = {key: [r for r in chosen if r["edition"] == key] for key in ed.ALL}
        sets["all"] = chosen
        if kind == "question":
            sets["english"] = [r for r in chosen if r["edition"] in ed.ENGLISH]
            sets["chinese"] = [r for r in chosen if r["edition"] in ed.CHINESE]
        by_kind[kind] = {k: summarize(v) for k, v in sets.items() if v}
    ok = all(
        2 * by_kind["question"][k]["joint"] > by_kind["question"][k]["n"]
        for k in ("english", "chinese")
    )
    b.publish(
        "book-result",
        tick,
        bound,
        **by_kind,
        files=files,
        writer=pin,
        emitted=measured,
        majority_both=ok,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
