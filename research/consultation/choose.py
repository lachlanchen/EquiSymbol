"""Enroll entries before any writer is run. Only the questions reach the heading reader."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from equisymbol.visual_dialogue import volume as v, ink
from research.visual_dialogue import common as c
from research.illustrated_order import choose as old
from research.visual_library import choose as vl, phrasing
from research.printed_questions.prepare import processor

E = c.BASE / "consultation"
W = c.HOME / "consultation"
DATA = W / "panel"
R = Path("research/consultation")
SPEC = "e083a8c1f45b72df7005044ea5d9b753fff1eebae4db33bd0ccfa494c6bda42e"
LAST = "9ec68abd2d99602e47f560cda8f7e05cee842ba2078f1cce3e9b505ea6ceb3bd"
SOURCE = E / "sources.json"
N = 64
ZH = (
    ("Mandarin", "definition"),
    ("Mandarin", "original meaning"),
    ("Mandarin", "說文"),
    ("Mandarin", "Cantonese"),
    ("Mandarin", "strokes"),
    ("definition", "radical"),
)
GROUPS = ("sign", "word")
PRESENTATIONS = ("typed", "picture")
STUDY = 1200381
PROMPTS = (
    (
        "What is the {what} of {head}? Copy just that value from the dictionary.",
        "请查一下“{head}”的{what}。只抄词典里这一项的原文。",
    ),
    (
        "I am checking the entry for {head}. Please give only its {what}, exactly as printed.",
        "我在核对“{head}”的资料。请照原样写下{what}，不要解释。",
    ),
    (
        "Could you look up {head} for me? I only need the {what} as it appears in the entry.",
        "帮我查一下“{head}”。只需要词条中的{what}，请原样抄录。",
    ),
    (
        "From the entry for {head}, quote only the {what}. Keep the wording and punctuation.",
        "请抄录“{head}”词条的{what}。保留原文和标点，只写答案。",
    ),
)


def pins():
    files = {
        **old.pins(),
        **c.pins(
            [
                R / "choose.py",
                vl.R / "phrasing.py",
                "research/printed_questions/prepare.py",
            ]
        ),
        str(old.OUT): LAST,
        str(E / "protocol.md"): SPEC,
    }
    c.verify(files)
    return files


def blocked():
    names, families, drawings = old.blocked()
    for entry in old.inputs(LAST):
        names.add(c.identity(entry["title"]))
        families.add(entry["family"])
        drawings.update(entry["rows"])
    return names, families, drawings


def number(*items):
    return c.digest(c.orjson.dumps([STUDY, *items]))


def photograph(q):
    result = ink.snapshot(q["text"], serif=True, damage=q["damage"])
    if "image" in q and ink.visual_hash(result) != q["image"]:
        raise ValueError("Question pixels changed")
    return result


def question(head, field, lang, key):
    x = int(number("phrase", key, field)[:12], 16) % len(PROMPTS)
    obs = PROMPTS[x][lang].format(head=head, what=phrasing.NAMES[field][lang])
    return dict(
        text=obs,
        language=("en", "zh")[lang],
        damage=1 + int(number("damage", key, field)[:7], 16) % 31,
    )


def independent_values(page, kind, ordinal, rank):
    """Necessary before painting. A unique print row can only drop a source field."""
    raw = {field: c.normalize(v0) for field, (v0, _) in v.facts(page)}
    for a, b in vl.KINDS[kind]:
        if a not in raw or b not in raw:
            continue
        # Preserve later choices if the first collides or cannot be rendered.
        x, z = raw[a], raw[b]
        if not x or not z or x in z or z in x:
            continue
        prompts = [
            c.normalize(question(page.head, k, (ordinal + i) % 2, rank)["text"])
            for i, k in enumerate((a, b))
        ]
        if not any(
            t == c.normalize(page.head) or any(t in p for p in prompts) for t in (x, z)
        ):
            return True
    return False


def eligible(page, table, pool, kind, ordinal, rank, tokenizer):
    fields = {
        slot.field: slot
        for slot in table.rows
        if slot.reading and len(slot.addresses) == 1
    }
    options = ZH if pool == "sign" else vl.KINDS[kind]
    pair = next((p for p in options if set(p) <= fields.keys()), None)
    if pair is None:
        return "no pair on sheet"
    answers = []
    questions = []
    for i, k in enumerate(pair):
        y = fields[k].reading
        if not all(ink.supported(y, t) for t in (False, True)):
            return "value typeface"
        ids = tokenizer.encode(y, add_special_tokens=False)
        if (
            not 1 <= len(ids) <= 40
            or max(ids) >= 151643
            or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != y
        ):
            return "answer length or encoding"
        q = question(page.head, k, (ordinal + i) % 2, rank)
        if not all(ink.supported(q["text"], t) for t in (True, False)):
            return "request typeface"
        q["image"] = ink.visual_hash(photograph(q))
        questions.append(q)
        answers.append(
            dict(
                field=k,
                text=y,
                address=fields[k].addresses[0],
                ink=fields[k].ink.digest,
            )
        )
    x, z = [c.normalize(y["text"]) for y in answers]
    if not x or not z or x in z or z in x:
        return "answer overlap"
    if any(
        t == c.normalize(page.head)
        or any(t in c.normalize(q["text"]) for q in questions)
        for t in (x, z)
    ):
        return "answer in prompt"
    picture, boxes = table.render()
    if len(boxes) != len(table.rows):
        raise AssertionError
    row = dict(
        rank=rank,
        family=page.group,
        title=page.head,
        ordinal=ordinal,
        kind=kind,
        pool=pool,
        sheet=ink.visual_hash(picture),
        questions=questions,
        rows=[m.ink.digest for m in table.rows],
    )
    return row, dict(rank=rank, answers=answers)


def build(spec):
    start = c.start()
    if spec != SPEC or SOURCE.exists() or DATA.exists():
        raise ValueError("Check source registration")
    files = pins()
    seen, groups, pictures = blocked()
    proc = processor()
    candidates = {
        k: sorted([(number(k, t), t) for _, t in members], reverse=True)
        for k, members in vl.candidates().items()
    }
    counts = Counter()
    info = dict(
        names=len(seen),
        families=len(groups),
        pictures=len(pictures),
        available={k: len(vv) for k, vv in candidates.items()},
    )
    print("available", info, flush=True)
    panel = []
    refs = []
    with v.library() as book:
        for pool in GROUPS:
            kinds = ("sign",) if pool == "sign" else tuple(vl.KINDS)
            items = []
            while len(items) < N and any(candidates[k] for k in kinds):
                for kind in kinds:
                    while len(items) < N and candidates[kind]:
                        rank, key = candidates[kind].pop()
                        page = book.lookup(key)
                        if page.group in groups or c.identity(page.head) in seen:
                            counts[pool + " earlier family"] += 1
                            continue
                        if pool == "word" and not independent_values(
                            page, kind, len(items), rank
                        ):
                            counts["word no admissible field combination"] += 1
                            continue
                        try:
                            table, _ = v.table(book, page)
                            forms = {
                                r.ink.digest for r in table.rows if r.field in v.STAGES
                            }
                            if forms & pictures or (pool == "sign" and not forms):
                                counts[pool + " repeated or absent drawing"] += 1
                                continue
                            result = eligible(
                                page,
                                table,
                                pool,
                                kind,
                                len(items),
                                rank,
                                proc.tokenizer,
                            )
                        except ValueError as e:
                            if not str(e).startswith(
                                (
                                    "No ink",
                                    "No visible glyph",
                                    "Use more compact",
                                    "A page has one",
                                    "Cluster beginning",
                                    "Use a shorter glyph",
                                )
                            ):
                                raise
                            counts[pool + " unprintable"] += 1
                            continue
                        if isinstance(result, str):
                            counts[pool + " " + result] += 1
                            continue
                        row, target = result
                        items.append(row)
                        refs.append(target)
                        seen.add(c.identity(page.head))
                        groups.add(page.group)
                        pictures.update(forms)
                        break
            if len(items) > 1:
                for x, y in zip(items, items[1:] + items[:1], strict=True):
                    assert x["family"] != y["family"]
                    x["donor"] = y["rank"]
            panel += items
            print("enrolled", pool, len(items), counts, flush=True)
    assert (
        len({x["family"] for x in panel})
        == len(panel)
        == len({x["sheet"] for x in panel})
    )
    assert len({q["image"] for x in panel for q in x["questions"]}) == 2 * len(panel)
    W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / "ledger"
        folder.mkdir()
        hashes = {
            k: c.rows(folder / (k + ".jsonl.gz"), records)
            for k, records in (("requests", panel), ("references", refs))
        }
        c.verify(files)
        folder.rename(DATA)
    enrolled = Counter(r["pool"] for r in panel)
    doc = dict(
        bindings=files,
        files=hashes,
        order=c.digest(c.orjson.dumps([r["rank"] for r in panel])),
        enrolled=enrolled,
        exclusions=counts,
        counts_by_kind=Counter(r["kind"] for r in panel),
        qualified=all(enrolled[k] >= 32 for k in GROUPS),
        census=info,
        cost=c.cost(start),
    )
    print("sources", c.save(SOURCE, doc), enrolled, flush=True)


def source(pin):
    meta = c.read(SOURCE, pin)
    if meta["bindings"] != pins() or not meta["qualified"]:
        raise ValueError("Unqualified or altered sources")
    rows = list(c.consume(DATA / "requests.jsonl.gz", meta["files"]["requests"]))
    if c.digest(c.orjson.dumps([r["rank"] for r in rows])) != meta["order"]:
        raise ValueError("Cohort changed")
    return rows


if __name__ == "__main__":
    build(*sys.argv[1:])
