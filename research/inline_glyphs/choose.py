"""Independent mixed review families. Only the earlier fit supplies supervision."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from radial.ilm.tokens import lexicon
from radial.stream_actions import Alphabet
from research.visual_dialogue import common as c, corpus
from research.visual_library import choose as old
from equisymbol.visual_dialogue import volume as v, ink
from .requests import NAMES, pick, rank, turns

R = Path("research/inline_glyphs")
E = c.BASE / "inline-glyphs"
W = c.HOME / "inline-glyphs"
DATA = W / "requests"
SOURCE = E / "requests.json"
PROTO = E / "protocol.md"
OLD = "44df9284c022d0b7103e01f211edeea7158814e2a422bff3f53cbc02fdb2e693"
DOMAINS = ("sign", "word")
EXAMPLES = tuple("水火木金土天地人日月牛") + ("nautical",)
BOUNDS = (48, 96)


def pins(plan):
    rec = c.read(old.E / "requests.json", OLD)
    if rec["bindings"] != old.checks():
        raise ValueError("Changed input inventory")
    files = {
        **rec["bindings"],
        str(old.E / "requests.json"): OLD,
        str(PROTO): plan,
        **c.pins(
            [
                R / "requests.py",
                R / "choose.py",
                "radial/stream_actions.py",
                "radial/stream_shelf.py",
            ]
        ),
    }
    c.verify(files)
    return files


def roles(pool, kind, table, alphabet, key):
    idx = {r.field: r for r in table.rows}

    def short(k):
        if k not in idx or k not in NAMES:
            return False
        t = idx[k].reading
        if not t or not t.strip() or "<|" in t or "\ufffd" in t:
            return False
        return 1 <= len(alphabet.encode(t)) <= BOUNDS[0]

    if pool == "sign":
        have = sorted(set(idx) & set(v.STAGES), key=lambda k: rank(key, k))
        if len(have) < 2:
            return
        a, b = have[:2]
        choices = [
            k
            for k in (
                "Mandarin",
                "definition",
                "original meaning",
                "glyph origin",
                "radical",
                "strokes",
            )
            if short(k)
        ]
        if not choices:
            return
        # Prefer the two fields most often available in practice, using some
        # other fields for number, mark and description questions.
        frequent = [k for k in choices if k in ("Mandarin", "definition")]
        if frequent and pick(key, "more") % 5:
            choices = frequent
        m = choices[pick(key, "type") % len(choices)]
        return [
            [(a, 1), (m, 0), (b, 1)],
            [(b, 1), (m, 0), (a, 1)],
            [(m, 0)],
            [(a, 1), (b, 1)],
        ]
    for a, b in old.KINDS[kind]:
        if not short(a) or not short(b) or idx[a].reading == idx[b].reading:
            continue
        if pick(key, "reverse") % 2:
            a, b = b, a
        return [[(a, 1), (b, 0)], [(a, 0), (b, 1)], [(a, 0)], [(b, 1)]]


def record(book, page, key, pool, kind, alphabet, held, blocks, counts):
    if not ink.supported(page.head) or "<|" in page.head:
        counts["unsupported title"] += 1
        return
    try:
        table, _ = v.table(book, page)
        image = table.render()[0]
    except ValueError as exc:
        if str(exc).startswith(
            (
                "No ink",
                "No visible",
                "Unprintable",
                "Use more compact",
                "A page has",
                "Incomplete",
                "Unsupported",
                "Unknown font",
                "Uncovered",
            )
        ):
            counts["page geometry"] += 1
            return
        raise
    rolesets = roles(pool, kind, table, alphabet, key)
    if not rolesets:
        counts["fields unavailable or too long"] += 1
        return
    drawings = [s.ink.digest for s in table.rows if s.field in v.STAGES]
    if held and blocks.intersection(drawings):
        counts["drawing overlap"] += 1
        return
    idx = {r.field: r for r in table.rows}
    calls = []
    for q in turns(page.head, key, rolesets, held):
        if not ink.supported(q["text"], q["serif"]) or not ink.supported(q["text"]):
            counts["question ink"] += 1
            return
        q["question"] = ink.visual_hash(old.student_photo(q))
        pieces = []
        for k, pic in q.pop("ops"):
            row = idx[k]
            pieces.append(
                dict(
                    field=k,
                    address=table.receive(row.ink),
                    mark=row.ink.digest,
                    picture=bool(pic),
                    text=None if pic else row.reading,
                )
            )
        q["pieces"] = pieces
        calls.append(q)
    assert len(calls) == (6 if held else 4) and len(
        set(q["question"] for q in calls)
    ) == len(calls)
    return dict(
        title=page.head,
        catalogue=v.normalized(page.head),
        family=page.group,
        rank=key,
        pool=pool,
        kind=kind,
        image=ink.visual_hash(image),
        rows=[r.ink.digest for r in table.rows],
        drawings=drawings,
        questions=calls,
    )


def prepare():
    alphabet = Alphabet.qwen(lexicon().alphabet.spelling)
    practice = old.source(OLD, "fit")
    earlier = practice + old.source(OLD, "review")
    old_groups = {p["family"] for p in earlier}
    old_heads = {c.identity(p["title"]) for p in earlier}
    prior = corpus.training(old.GENERAL)
    old_heads.update(p["head"] for p in prior if p.get("head"))
    old_groups.update(p["family"] for p in prior if p.get("family"))
    del prior
    old_heads.update(map(c.identity, EXAMPLES))
    images = {mark for p in practice for mark in p["drawings"]}
    train_stats = Counter()
    dev_stats = Counter()
    fits = {k: [] for k in DOMAINS}
    held = []
    with v.library() as book:
        for s in sorted(practice, key=lambda r: rank("fit", r["rank"])):
            pool = s["pool"]
            if len(fits[pool]) >= 1536:
                continue
            key = rank("fit", s["rank"])
            item = record(
                book,
                book.lookup(s["title"]),
                key,
                pool,
                s["kind"],
                alphabet,
                False,
                set(),
                train_stats,
            )
            if item:
                assert (
                    item["family"] == s["family"]
                    and item["image"] == s["images"]["clear"]
                    and item["rows"] == s["rows"]
                )
                fits[pool].append(item)
        per = 8 * (min(map(len, fits.values())) // 8)
        print("fit", per, train_stats, flush=True)
        if per < 512:
            raise ValueError("Too few eligible training families")
        fit = [r for k in DOMAINS for r in fits[k][:per]]
        candidates = old.candidates()
        for pool in DOMAINS:
            kinds = ("sign",) if pool == "sign" else tuple(old.KINDS)
            used = 0
            while used < 64 and any(candidates[k] for k in kinds):
                for kind in kinds:
                    options = candidates[kind]
                    while options and used < 64:
                        key, head = options.popleft()
                        if c.identity(head) in old_heads:
                            dev_stats["old head"] += 1
                            continue
                        page = book.lookup(head)
                        if page.group in old_groups:
                            dev_stats["old family"] += 1
                            continue
                        item = record(
                            book,
                            page,
                            key,
                            pool,
                            kind,
                            alphabet,
                            True,
                            images,
                            dev_stats,
                        )
                        if item is None:
                            continue
                        held.append(item)
                        used += 1
                        old_heads.add(c.identity(head))
                        old_groups.add(page.group)
                        images.update(item["drawings"])
                        break
            print(pool, used, dev_stats, flush=True)
            if used < 48:
                raise ValueError("Short review cohort")
    assert len({r["family"] for r in fit + held}) == len(fit) + len(held)
    assert not {r["image"] for r in fit} & {r["image"] for r in held}
    assert not {q["question"] for r in fit for q in r["questions"]} & {
        q["question"] for r in held for q in r["questions"]
    }
    for rows in (fit, held):
        for i, r in enumerate(rows):
            r["ordinal"] = i
    return fit, held, dict(fit=train_stats, review=dev_stats)


def project(r):
    # The answering process receives only original headings, page geometry
    # and requests. No target values, operation labels or counterpart links.
    return {
        k: v
        for k, v in r.items()
        if k not in ("questions", "drawings", "kind", "catalogue")
    } | {
        "questions": [
            {k: q[k] for k in ("text", "serif", "damage", "question")}
            for q in r["questions"]
        ]
    }


def census(rows):
    qs = [q for r in rows for q in r["questions"]]
    return dict(
        groups=Counter(r["pool"] for r in rows),
        strata=Counter(r["kind"] for r in rows),
        requests=len(qs),
        chinese_questions=sum(q["zh"] for q in qs),
        historical_images=len({m for r in rows for m in r["drawings"]}),
        typed_fields=Counter(
            p["field"] for q in qs for p in q["pieces"] if not p["picture"]
        ),
        order=c.digest(c.orjson.dumps([r["rank"] for r in rows])),
    )


def build(plan):
    clock = c.start()
    if DATA.exists() or SOURCE.exists():
        raise FileExistsError(DATA)
    files = pins(plan)
    fit, review, skipped = prepare()
    W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=W) as tmp:
        target = Path(tmp) / "registered"
        target.mkdir()
        hashes = {
            name: c.rows(target / (name + ".jsonl.gz"), rows)
            for name, rows in [
                ("fit", fit),
                ("review", map(project, review)),
                ("answers", review),
            ]
        }
        c.verify(files)
        target.rename(DATA)
    out = dict(
        files=hashes,
        cost=c.cost(clock),
        skipped=skipped,
        bindings=files,
        plan=plan,
        census=dict(fit=census(fit), review=census(review)),
    )
    print("enrollment", c.save(SOURCE, out), out["cost"])


def source(pin, part):
    if part not in ("fit", "review"):
        raise ValueError("Joint output closure required")
    rec = c.read(SOURCE, pin)
    if rec["bindings"] != pins(rec["plan"]):
        raise ValueError("Changed records")
    cases = list(c.consume(DATA / (part + ".jsonl.gz"), rec["files"][part]))
    assert (
        c.digest(c.orjson.dumps([r["rank"] for r in cases]))
        == rec["census"][part]["order"]
    )
    return cases


if __name__ == "__main__":
    build(*sys.argv[1:])
