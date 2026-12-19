"""Original WMT21 news directions. No page or answer text is released."""

from collections import Counter
from research.tied_writing import news as old
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as xml
from time import perf_counter
import sys


from research.context_writing import reserve as first
from research.glyph_law import inputs as data
from research.stream_legend import sha, read, write

base = first.base
norm = base.panel.norm
PUBLIC = Path("evidence/stream-v1/paired-meaning/")
LOCAL = Path(".local/stream-v1/paired-meaning/")
PLAN = PUBLIC / "news.md"
REGISTER = "fbd32499067ab82d490758982b3bb649db71c2678ae031e70fc1a5d591147af3"
PREVIOUS = "9e8ea917504badfb3a2717f20a9f90553736f47f6f7fa7676200405da86142dc"
SHA = {
    "zh": "e9bf89d6f3baeade332814d323bd1819bda82abb873a99d1d38bc36b25464344",
    "en": "3a8d1efb8e0a7a2847ec236eac5677d8b48523611e702699eee694d1e5cce8ba",
}
MANIFEST = PUBLIC / "news.json"
PANEL = LOCAL / "news"
ORDER = (("zh", "en"), ("en", "zh"))
NUMBER = dict(zh=(156, 1948), en=(68, 1002))


keep, format_rows = old.keep, old.format_rows


def path(lang, other):
    return LOCAL / f"newstest2021.{lang}-{other}.all.xml"


def segments(dataset, lang, other):
    if dataset.tag != "dataset" or dataset.get("id") != "newstest2021":
        raise ValueError("Unexpected collection")
    documents = set()
    for row in dataset:
        if "testsuite" in row.attrib:
            continue
        doc = row.get("id")
        if (
            not doc
            or doc in documents
            or row.tag != "doc"
            or row.get("origlang") != lang
        ):
            raise ValueError("Unexpected document")
        documents.add(doc)
        (s,) = row.findall("src")
        (t,) = row.findall('ref[@translator="A"]')
        if s.get("lang") != lang or t.get("lang") != other:
            raise ValueError("Wrong languages")
        last = 0
        for a, b in zip(s.iter("seg"), t.iter("seg"), strict=True):
            last += 1
            if (
                a.get("id") != b.get("id")
                or a.get("id") != str(last)
                or len(a)
                or len(b)
            ):
                raise ValueError("Mismatched segment")
            if not (a.text or "").strip() or not (b.text or "").strip():
                raise ValueError("Missing sentence")
            yield doc, last, a.text.strip(), b.text.strip()
        if not last:
            raise ValueError("Empty document")


def original():
    for lang, other in ORDER:
        f = path(lang, other)
        if not __debug__ or sha(f) != SHA[lang]:
            raise ValueError("Require original task archive")
        rows = list(segments(xml.parse(f).getroot(), lang, other))
        assert (len({r[0] for r in rows}), len(rows)) == NUMBER[lang]
        for j, (doc, unit, s, t) in enumerate(rows):
            key = base.digest(f"WMT21/{lang}/{doc}/{unit}\n" + s + "\n" + t)
            yield dict(
                source=lang,
                direction=other,
                doc=doc,
                segment=unit,
                index=j,
                key=key,
                **{lang: s, other: t},
            )


def repeated():
    blocked, pins = old.repeated()
    ledger = old.verify(PREVIOUS)
    rows = read(old.PANEL / "rows.json")
    assert len(rows) == ledger["count"] == 1798
    before = len(blocked)
    for row in rows:
        blocked.update(norm(row[k]) for k in ("en", "zh"))
    assert len(blocked) - before == 2 * len(rows)
    pins["wmt20"] = dict(
        release=PREVIOUS,
        rows=ledger["files"]["rows"],
        extra_forms=len(blocked) - before,
    )
    return blocked, pins


def candidates(blocked):
    rows = []
    report = {k: Counter() for k, _ in ORDER}
    tok = base.old.native_codec()
    for r in original():
        counts = report[r["source"]]
        a, b = r["en"], r["zh"]
        if not re.search("[A-Za-z]", a) or not re.search("[\u3400-\u9fff]", b):
            counts["script"] += 1
        elif (
            min(len(base.search.retained(a)), len(base.search.retained(b))) < 8
            or max(len(a), len(b)) > 191
        ):
            counts["width"] += 1
        elif norm(a) in blocked or norm(b) in blocked:
            counts["earlier"] += 1
        elif base.chat(r[r["source"]], r["direction"], tok) is None:
            counts["clipped"] += 1
        else:
            counts["screen"] += 1
            rows.append(r)
    for lang in report:
        assert sum(report[lang].values()) == NUMBER[lang][1]
    return rows, report


def links():
    if (
        sha(PLAN) != REGISTER
        or any(sha(path(a, b)) != SHA[a] for a, b in ORDER)
        or not __debug__
    ):
        raise ValueError("Changed news source or protocol")
    return dict(
        register=REGISTER,
        source=SHA,
        screening=sha(old.old.__file__),
        previous=PREVIOUS,
        code=sha(__file__),
        previous_code=sha(old.__file__),
        projection=sha(first.__file__),
        loader=sha(first.latest.__file__),
    )


def verify(pin):
    if not pin or sha(MANIFEST) != pin:
        raise ValueError("Authenticate both news directions")
    info = read(MANIFEST)
    assert info["binding"] == links()
    for k in ("rows", "prompts", "answers", "proof"):
        assert sha(PANEL / (k + ".json")) == info["files"][k]
    return info


def inputs(pin):
    n = verify(pin)["count"]
    rows = read(PANEL / "prompts.json")
    if n != len(rows) or any(set(r) != {"id", "tokens", "prompt"} for r in rows):
        raise ValueError("Unexpected news inputs")
    return rows


def main(pin):
    start = perf_counter()
    owner = data.bounds(8, False)
    if pin != REGISTER or MANIFEST.exists() or PANEL.exists():
        raise ValueError("Require registered, unpublished panel")
    fixed = links()
    blocked, prior = repeated()
    info = base.bindings(prior["earlier"])
    rows, counts = candidates(blocked)
    print("news", counts, flush=True)
    ledger, proof, hits = base.screen(rows)
    chosen, selection = keep(rows, hits, blocked)
    assert int(hits.any(axis=1).sum()) == sum(
        v.get("overlap", 0) for v in selection.values()
    )
    assert sum(x["screen"] for x in counts.values()) == len(rows)
    for lang, _ in ORDER:
        assert sum(counts[lang].values()) == NUMBER[lang][1]
        assert (
            sum(selection[lang].get(k, 0) for k in ("overlap", "duplicate", "selected"))
            == counts[lang]["screen"]
        )
    prompts, refs = format_rows(chosen)
    assert links() == fixed and info == base.bindings(prior["earlier"])
    with TemporaryDirectory(dir=LOCAL) as temp:
        dest = Path(temp) / "ready"
        dest.mkdir()
        files = {}
        for k, x in dict(
            prompts=prompts,
            rows=chosen,
            answers=refs,
            proof=dict(witnesses=proof, hits=hits.tolist()),
        ).items():
            path = dest / (k + ".json")
            write(path, x)
            files[k] = sha(path)
        cost = base.receipt(owner, start)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400
        result = dict(
            binding=fixed,
            previous=prior,
            sources=info,
            raw=NUMBER,
            eligibility=counts,
            corpus=ledger,
            choice=selection,
            files=files,
            count=len(chosen),
            cost=cost,
            qualified=all(
                x["documents"] >= 48 and x.get("selected", 0) >= 256
                for x in selection.values()
            ),
        )
        dest.rename(PANEL)
        write(MANIFEST, result)
    assert inputs(sha(MANIFEST)) == prompts
    print("terminal", sha(MANIFEST), result["qualified"], len(chosen), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
