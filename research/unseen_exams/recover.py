"""Reconstruct admissions with another traversal before any inference."""

from collections import Counter
import re
import sys
import unicodedata

from . import study as s, source
from .study import c, prior
from research.novel_pages import reserve as old
from research.ink_prediction import study as program
from research.twin_print.draw import LAYOUTS, page as print_page
from equisymbol.visual_dialogue import answer_extent, ink

terms = "下列 以下 选项 说法 哪一项 哪个选项 哪项 选择 哪句 哪句话 哪一说法".split()


def normal(v):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", v).casefold())


def fields():
    for f in source.BLOBS:
        if not f.endswith("-test"):
            for parts, prompts, ident in source.corpus(f):
                yield " ".join(parts)
                yield from (r["question"] for r in prompts)
    for path in (
        *(
            prior.HERE / f"data/raw/bipar/Monolingual_ZH_{name}.json"
            for name in prior.OLD
        ),
        prior.TRIAL,
        *(old.pairs.ORIGINAL / f"cmrc2018_{k}.json" for k in old.pairs.FILES),
    ):
        for article in c.read(path)["data"]:
            for para in article["paragraphs"]:
                yield para["context"]
                for q in para["qas"]:
                    yield q["question"]
    course = c.read(c.E / "training.json", program.TRAIN)
    count = 0
    for v in c.consume(c.W / "training.jsonl.gz", course["training"]):
        count += 1
        for x in ("question", "page"):
            value = v.get(x)
            if isinstance(value, str):
                yield value
                for lang in ["en", "zh"]:
                    if value.startswith(c.COPY[lang]):
                        yield value[len(c.COPY[lang]) :]
    assert count == 32768


def windows(t):
    for start in range(len(t) - 47):
        yield t[start : start + 48]


def separated(p, a, b):
    return "".join(a.split()) != "".join(b.split()) and (
        p.index(a) + len(a) <= p.rindex(b) or p.index(b) + len(b) <= p.rindex(a)
    )


def proofprint(p, q):
    rendered = {}
    for face in LAYOUTS:
        values = rendered[face] = {}
        for mode in s.VIEWS:
            a = (
                print_page(p, q, face)
                if mode == "normal"
                else old.printed(p, q, face, mode)
            )
            b = answer_extent.sheet(a)
            if max(z.width * z.height for z in [a, b]) > 2560 * 1024:
                raise ValueError("too large")
            values[mode] = [ink.visual_hash(z) for z in [a, b]]
    return rendered


def recover(gate):
    allrows = []
    for g in s.GENRES:
        for i, (ps, qa, k) in enumerate(source.corpus(g + "-test")):
            p = " ".join(ps)
            allrows.append((c.digest("exam-29\n" + p), g, i, k, p, qa))
    fragments = {v for r in allrows if len(r[-1]) > 1 for v in windows(normal(r[-2]))}
    oldfields = set()
    conflicts = set()
    for f in fields():
        v = normal(f)
        oldfields.add(v)
        conflicts.update(x for x in windows(v) if x in fragments)
    keys = set()
    resolved = 0
    for rank, g, i, k, p, qa in sorted(allrows):
        if len(qa) < 2 or k in keys:
            continue
        v = normal(p)
        runs = set(windows(v))
        if not v or v in oldfields or gate.overlaps(p) or runs & conflicts:
            continue
        best = None
        for j, q in enumerate(qa):
            t = q["question"]
            a = q["answer"]
            h = normal(t)
            if (
                not h
                or h in oldfields
                or any(b in t for b in terms)
                or gate.overlaps(t)
            ):
                continue
            if not (a in p and 1 <= len("".join(a.split())) <= 128):
                continue
            try:
                left = proofprint(p, t)
            except ValueError:
                continue
            for m in range(j + 1, len(qa)):
                b = qa[m]["answer"]
                item = qa[m]["question"]
                z = normal(item)
                if (
                    not z
                    or z in oldfields
                    or h == z
                    or gate.overlaps(item)
                    or any(w in item for w in terms)
                    or b not in p
                    or not 1 <= len("".join(b.split())) <= 128
                ):
                    continue
                if not separated(p, a, b):
                    continue
                try:
                    right = proofprint(p, item)
                except ValueError:
                    continue
                best = [(j, t, a, left), (m, item, b, right)]
                break
            if best:
                break
        if best:
            keys.add(k)
            conflicts |= runs
            oldfields.update([v, *(normal(rec[1]) for rec in best)])
            yield rank, g, i, c.digest(k), p, best
            resolved += 1
            if resolved >= 96:
                break


def main(auth):
    tick = s.begin("reproduction")
    report = s.read("reservation", auth)
    count = Counter()
    hashes = []
    addresses = list(c.consume(s.PAGES, report["files"][s.PAGES.name]))
    keys = list(c.consume(s.KEYS, report["files"][s.KEYS.name]))
    proof = recover(old.guard())
    for pos, (page, gold, independent) in enumerate(
        zip(addresses, keys, proof, strict=True)
    ):
        rank, g, i, doc, p, both = independent
        assert page["passage"] == p
        count[g] += 1
        for a in [page, gold]:
            assert (a["id"], a["genre"], a["ordinal"], a["key"], a["index"]) == (
                rank,
                g,
                i,
                doc,
                pos,
            )
        for (j, q, answer, views), z, ref in zip(
            both, page["prompts"], gold["gold"], strict=True
        ):
            assert (j, q, views) == (z["index"], z["question"], z["hashes"])
            indices = [
                m.start() for m in re.finditer("(?=" + re.escape(answer) + ")", p)
            ]
            assert [(v["start"], v["stop"], v["text"]) for v in ref] == [
                (m, m + len(answer), answer) for m in indices
            ]
            for face, images in views.items():
                hashes.extend(images[t] for t in s.VIEWS)
    assert dict(count) == report["genres"] and len(addresses) == report["documents"]
    assert len(hashes) == len(addresses) * 12
    s.publish(
        "reproduction",
        tick,
        report["bindings"] | s.bind(s.R / "recover.py", s.path("reservation")),
        reservation=auth,
        verified=True,
        prints=len(hashes),
        photographs=2 * len(hashes),
        genres=count,
        order=c.digest(c.orjson.dumps(hashes)),
        documents=len(addresses),
        paired=report["paired"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
