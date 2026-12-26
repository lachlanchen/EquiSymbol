"""Rank the source books, reserve both questions and keep answer addresses apart."""

from collections import Counter
from hashlib import sha256
import re
from equisymbol.visual_dialogue import volume as v, atlas_book as public, ink
from radial.stream_folio import Glyph
from research.inline_glyphs import choose
from research.page_alphabet import study as prior
from research.visual_dialogue import common as c
from research.visual_library import ledger
from . import study as s

PAIRS = (
    ("entry", "origin"),
    ("entry", "parts"),
    ("entry", "base"),
    ("entry", "source form"),
    ("root form", "source form"),
    ("root", "root gloss"),
    ("root form", "origin"),
    ("ancestor", "source language"),
    ("meaning", "type"),
    ("base", "suffix"),
    ("prefix", "base"),
)


def questions(pool, head, pair):
    if pool == "sign":
        return (
            f"How did the shape of {head} change? Show the earliest and then the latest form on the page. Compare a visible feature.",
            f"请比较「{head}」的字形。先展示本页最晚的字形，再展示最早的字形，简述一处看得见的变化。",
        )
    a, b = pair
    return (
        f'For "{head}", show the {a} and then the {b} from this page. Explain how the two are connected.',
        f"关于英文词 “{head}”，请先展示本页的 {b}，再展示 {a}，用中文解释两项之间的关系。",
    )


def rank(pool, name):
    return sha256(
        ("glyph-citations/26/" + pool + "/" + v.normalized(name)).encode()
    ).hexdigest()


def flatten(book, pool, exclude, used):
    skipped = Counter()
    names = (
        list(book.entries)
        if pool == "sign"
        else [
            x[0]
            for x in book.db.execute("select name from pages")
            if re.fullmatch("[a-z]{3,32}", x[0])
        ]
    )
    cases = []
    truth = []
    for name in sorted(names, key=lambda h: rank(pool, h)):
        if v.normalized(name) in exclude:
            skipped["excluded"] += 1
            continue
        raw = book.lookup(name)
        if raw is None or raw.group in used:
            skipped["group"] += 1
            continue
        if pool == "word" and not re.fullmatch("[a-zA-Z]{3,32}", raw.head):
            skipped["title"] += 1
            continue
        if pool == "word":
            fields = dict(v.facts(raw))
            if not any(a in fields and b in fields for a, b in PAIRS):
                skipped["no_pair"] += 1
                continue
        elif len(v.pictures(raw)) < 3:
            skipped["no_pair"] += 1
            continue
        try:
            table, _ = v.table(book, raw)
            p = ledger.summary(table)
            rotated = ledger.summary(table.rotated())
            photo, boxes = table.render()
        except ValueError:
            skipped["render"] += 1
            continue
        assert all(
            Glyph.from_image(photo.crop(b)) == r.ink
            for b, r in zip(boxes, table.rows, strict=True)
        )
        fields = {r.field: r for r in table.rows if len(r.addresses) == 1}
        if pool == "sign":
            keys = [key for key in public.STAGES if key in fields]
            pair = (keys[0], keys[-1]) if len(keys) >= 3 else None
        else:
            pair = next(((a, b) for a, b in PAIRS if a in fields and b in fields), None)
        if pair is None:
            skipped["hidden"] += 1
            continue
        queries = questions(pool, raw.head, pair)
        if not all(ink.supported(q) for q in queries):
            skipped["unsupported"] += 1
            continue
        assert p != rotated
        heads = dict(
            index=len(cases),
            pool=pool,
            rank=rank(pool, name),
            title=raw.head,
            group=raw.group,
            supplied=p,
            moved=rotated,
            questions=[
                dict(text=q, photo=ink.visual_hash(ink.snapshot(q))) for q in queries
            ],
        )
        cases.append(heads)
        truth.append(
            dict(
                rank=heads["rank"],
                fields=pair,
                marks=[fields[k].ink.digest for k in pair],
            )
        )
        used.add(raw.group)
        if len(cases) == 32:
            break
    assert len(cases) >= 16, (pool, len(cases), skipped)
    return (
        cases,
        truth,
        dict(
            n=len(cases),
            visited_rejected=skipped,
            ranked=len(names),
            last_rank=cases[-1]["rank"],
        ),
    )


def main():
    t = s.begin("data")
    bound = s.bind(public.PUBLIC, v.MANIFEST)
    previous = [r for k in ("fit", "review") for r in choose.source(prior.REQUESTS, k)]
    assert len(previous) == 3200
    excluded = {v.normalized(r["title"]) for r in previous}
    used = {r["family"] for r in previous}
    queries = []
    references = []
    info = {}
    for pool, edition in (("sign", "commons"), ("word", "fit")):
        with public.open_book(edition) as bank:
            subset, marks, stat = flatten(bank, pool, excluded, used)
            queries += subset
            references += marks
            info[pool] = stat | dict(edition=bank.identity)
    assert len({x["rank"] for x in queries}) == len(queries)
    print("source counts", info, flush=True)
    s.publish(
        "data",
        t,
        bound,
        pools=info,
        excluded=len(excluded),
        requests=len(queries) * 2,
        sources=c.rows(s.W / "sources.jsonl.gz", queries),
        references=c.rows(s.W / "targets.jsonl.gz", references),
    )


if __name__ == "__main__":
    main()
