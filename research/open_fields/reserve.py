"""Reconstruct the fresh addresses, absence controls and query images."""

from collections import defaultdict, Counter
from itertools import combinations
import json
import re
import sqlite3
import string
import unicodedata
from zipfile import ZipFile, ZipInfo

from equisymbol.document_eye import pages
from radial.stream_folio import png
from research.printed_fields import reserve as original
from . import study as h
from .study import c, base as f

QUOTAS = {"ayto": (96, 48), "jin-root": (48, 20), "jin-affix": (28, 12)}
FRAMES = (
    "Which code does Ayto print next to ‘{}’?",
    "Please read the date beside the word ‘{}’.",
)


def spellings(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    base = "".join(s for s in folded if not unicodedata.combining(s))
    words = re.findall("[a-z]+", base)
    if words:
        yield "".join(words)
        yield from words


def inventory(k, info, report):
    """Check all editorial fields and the complete head index, including aliases."""
    path = c.check(original.records(k), info[k]["editorial"])
    names, count = set(), Counter()
    with open(path, encoding="utf8") as fp:
        for row in map(json.loads, fp):
            word = row.get("headword") or ""
            names.update(spellings(word))
            names.update(spellings(row.get("display_headword") or ""))
            if re.fullmatch("[a-z]{5,16}", word):
                count[word] += 1
            cells = row.get("cells")
            if cells and cells[0]:
                line = next((s for s in cells[0].splitlines() if s.strip()), "")
                names.update(spellings(line))
    db = c.check(original.roster.database(k), report["headers"][k]["database"])
    with sqlite3.connect(
        "file:" + str(db) + "?mode=ro&immutable=1", uri=True
    ) as source:
        for (word,) in source.execute(
            "SELECT DISTINCT head FROM text WHERE kind='entry'"
        ):
            if word:
                names.update(spellings(word))
    return names, {w for w in count if count[w] == 1}


def take(k, pool, ignore, used):
    available = defaultdict(list)
    for r in pool:
        if (
            r["page"] not in ignore
            and r["word"] not in used
            and re.fullmatch("[a-z]{5,16}", r["word"])
            and (k != "ayto" or r["code"] is not None)
        ):
            available[r["page"]].append(r)
    output = []
    total = 0
    for page in sorted(available, key=lambda n: c.digest(f"OpenField1/{k}/{n}")):
        ordered = sorted(
            available[page],
            key=lambda r: c.digest(f"OpenField1/{k}/{page}/{r['word']}"),
        )
        if k == "ayto":
            pair = next(
                ([x, y] for x, y in combinations(ordered, 2) if x["code"] != y["code"]),
                [],
            )
        else:
            pair = ordered[:1]
        if not pair:
            continue
        if total < QUOTAS[k][0]:
            output.extend(dict(x, slot=i, cluster=total) for i, x in enumerate(pair))
        total += 1
    return output, total


def negatives(book, word, others, banned):
    """Translate only the head, leaving the request style fixed across controls."""

    def rank(mode, x):
        return c.digest(f"OpenField1/{mode}/{book}/{word}/{x}")

    other = min(
        (w for w in others if w not in banned),
        key=lambda w: (abs(len(w) - len(word)), rank("other", w)),
    )
    changes = {
        word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        for i in range(len(word) - 1)
        if word[i] != word[i + 1]
    }
    choices = changes - banned - {other, word}
    change = "transposition"
    if not choices:
        change = "substitution"
        choices = (
            {
                word[:i] + x + word[i + 1 :]
                for i, old in enumerate(word)
                for x in string.ascii_lowercase
                if x != old
            }
            - banned
            - {other, word}
        )
    return other, min(choices, key=lambda v: rank("typo", v)), change


def collection():
    old = f.get("sources", h.SOURCE)
    primary, report = f.history()
    earlier, exclude = original.old_pages(primary, report)
    fit = f.rows(old, f.TRAIN)
    prior = f.rows(old, f.FAMILIES)
    assert len(prior) == 288 and len(fit) == 4510 and len(exclude) == 667
    for r in fit + prior:
        earlier[r["key"]].add(r["page"])
        exclude.add(r["word"])
    used = set(exclude)
    roster, observed, heads, summaries = [], {}, {}, {}
    for k in h.NAMES:
        c.check(f.pdf(k), old["books"][k]["pdf"])
        observed[k], heads[k] = inventory(k, old["books"], report)
        listings = list(original.examples(k, report))
        items, total = take(k, listings, earlier[k], used)
        assert all(r["word"] in heads[k] and r["page"] not in earlier[k] for r in items)
        chosen = {r["word"] for r in items}
        assert len(chosen) == len(items) and not chosen.intersection(used)
        used.update(chosen)
        roster.extend(items)
        n = len({r["page"] for r in items})
        summaries[k] = dict(
            candidates=total,
            pages=n,
            quota=QUOTAS[k][0],
            missing=QUOTAS[k][0] - n,
            qualified=n >= QUOTAS[k][1],
            excluded_pages=len(earlier[k]),
            inventory=len(observed[k]),
            real=len(items),
            same_length=0,
            transposition=0,
            substitution=0,
        )
    assert {r["word"] for r in roster}.isdisjoint(exclude)
    distractors = {
        k: set.union(*(heads[t] for t in h.NAMES if t != k)) for k in h.NAMES
    }
    for r in roster:
        k, w = r["key"], r["word"]
        wrong, near, variant = negatives(k, w, distractors[k], used | observed[k])
        assert wrong != near and {wrong, near}.isdisjoint(observed[k] | used)
        used.update((wrong, near))
        summaries[k]["same_length"] += int(len(wrong) == len(w))
        summaries[k][variant] += 1
        r.update(other_book=wrong, near=near, variant=variant, real=w)
    assert len(used) - len(exclude) == 3 * len(roster)
    return roster, summaries, len(exclude)


def records(keys, archive):
    """Shuffle all questions by image address. Give inference only the picture."""
    seen, cases = set(), []
    for k, r in enumerate(keys):
        for group in h.GROUP:
            w = r[group]
            for task in ("entry", "date") if r["key"] == "ayto" else ("entry",):
                text = w if task == "entry" else FRAMES[r["cluster"] % 2].format(w)
                for face in h.FORM:
                    damage = 0 if face == "normal" else 1 + r["cluster"] % 26
                    picture = original.render(text, damage)
                    raw = png(picture)
                    addr = c.digest(raw)
                    assert addr not in seen
                    seen.add(addr)
                    archive.writestr(ZipInfo(addr + ".png"), raw)
                    q = dict(
                        book=r["key"],
                        task=task,
                        picture=addr,
                        rgb=pages.identity(picture),
                    )
                    label = dict(
                        idx=k, group=group, face=face, text=text, damage=damage
                    )
                    cases.append((q, label))
    return sorted(cases, key=lambda x: x[0]["picture"])


def main():
    tick, bind = h.open_stage(
        "sources",
        h.R / "reserve.py",
        f.path("sources"),
        f.R / "reserve.py",
        f.S / "pages.py",
        "equisymbol/visual_dialogue/ink.py",
        "radial/stream_folio.py",
    )
    keys, summaries, excluded = collection()
    cases = []

    def pack(fp):
        with ZipFile(fp, "w") as bank:
            cases.extend(records(keys, bank))

    img = c.install(h.W / h.PICTURES, pack)
    queries = [dict(id=i, **q) for i, (q, _) in enumerate(cases)]
    refs = [dict(id=i, **y, **keys[y["idx"]]) for i, (_, y) in enumerate(cases)]
    assert len(queries) == len(refs) == 6 * (len(keys) + summaries["ayto"]["real"])
    store = {
        h.PICTURES: img,
        h.QUESTIONS: c.rows(h.W / h.QUESTIONS, queries),
        h.KEY: c.rows(h.W / h.KEY, refs),
    }
    for name, expected in ((h.QUESTIONS, queries), (h.KEY, refs)):
        assert h.rows(dict(files=store), name) == expected
    print("enrolled", summaries, flush=True)
    h.publish(
        "sources",
        tick,
        bind,
        prior=h.SOURCE,
        excluded_words=excluded,
        files=store,
        books=summaries,
        questions=len(cases),
        qualified=all(x["qualified"] for x in summaries.values()),
    )


if __name__ == "__main__":
    main()
