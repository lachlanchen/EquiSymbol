"""Contiguous four-paragraph views of authentic encyclopedia articles."""

from collections import Counter
from hashlib import sha256
from itertools import groupby
from research.visual_evidence import project, sources
from research.reading_windows import build
from . import study as s
from .study import c


def infile(part):
    assert part in ("train", "dev")
    file = f"{part}-v2.0.json"
    return c.check(sources.ROOT / file, sources.FILES[file]["sha256"])


def papers(training):
    part = "train" if training else "dev"
    infile(part)
    filtered = None
    if training:
        manifest = c.read(sources.OUT, s.COURSE)
        filtered = {
            tuple(r["address"]): r
            for r in project.rows("train", manifest)
            if r["language"] == "en"
        }
        assert len(filtered) == 80678
    for position, title, p, item in sources.official("en", part):
        if filtered is not None:
            r = filtered.pop(position, None)
            if r is None:
                continue
            original, status = sources.available(
                "en", position, sources.group("en", title, p), p, item
            )
            assert original == r and status in ("absent", "present")
        else:
            sites, _ = sources.intervals(p, item)
            r = dict(
                address=position,
                passage=p,
                question=item["question"],
                absent=item["is_impossible"],
                sites=sites,
                id=item["id"],
            )
        yield r
    assert not filtered


def pages(rows, inventory):
    """Yield blocks after breaking at every missing publisher paragraph."""
    last = None
    block = []
    for (a, p), stream in groupby(rows, key=lambda x: tuple(x["address"][:2])):
        items = list(stream)
        value = items[0]["passage"]
        assert all(x["passage"] == value for x in items)
        inventory["paragraphs"] += 1
        inventory["questions"] += len(items)
        if last != (a, p - 1):
            if last is not None:
                assert last < (a, p)
            inventory["incomplete"] += len(block)
            block = []
        last = a, p
        block.append((value, items))
        if len(block) < 4:
            continue
        inventory["pages"] += 1
        text = " ".join(q[0] for q in block)
        if 1000 <= len(text) <= 3350:
            inventory["admitted_pages"] += 1
            yield a, p - 3, text, block
        else:
            inventory["width"] += 1
        block = []
    inventory["incomplete"] += len(block)
    assert 4 * inventory["pages"] + inventory["incomplete"] == inventory["paragraphs"]


def assemble(training):
    count = Counter()
    result = []
    for a, start, page, parts in pages(papers(training), count):
        offset = 0
        for p, (text, rows) in enumerate(parts, start):
            assert text == page[offset : offset + len(text)]
            for x in rows:
                q = x["question"]
                sites = x["sites"]
                if x["absent"] or not sites or (training and len(sites) != 1):
                    continue
                if not (0 < len(q) <= 256 and q.strip()):
                    continue
                target = []
                for i, j in sites:
                    assert 0 <= i < j <= len(text) and j - i <= 96
                    assert page[offset + i : offset + j] == text[i:j]
                    target.append((offset + i, offset + j))
                key = x["id"]
                r = dict(
                    key=key,
                    passage=page,
                    question=q,
                    sites=target,
                    absent=False,
                    language="en",
                    collection="SQuAD",
                    article=a,
                    first=start,
                    paragraph=p,
                )
                _, labels = build.windows(r)
                assert sum(map(len, labels)) == len(target)
                result.append(r)
                if not training:
                    break
            offset += 1 + len(text)
    assert len({x["key"] for x in result}) == len(result)
    count["eligible"] = len(result)
    if training:
        result.sort(
            key=lambda r: sha256(("ArticleLesson1/" + r["key"]).encode()).digest()
        )
        result = result[:24576]
    else:
        assert len({(r["article"], r["paragraph"]) for r in result}) == len(result)
    count.update(
        retained=len(result),
        represented_pages=len({(r["article"], r["first"]) for r in result}),
        represented_articles=len({r["article"] for r in result}),
    )
    return result, dict(count)
