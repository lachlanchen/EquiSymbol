"""Create auditable training examples without calling a model or reading the reserved cases."""

from collections import Counter
from functools import lru_cache
import random
import sys
import unicodedata

from . import study as s
from .study import c
from .selection import letters, text

PLAN = "fa58a907611c4e290028432e7589d085fe8e8c2cab69fa6d1a34052cbc57537f"
SEED = 20270103
LABELS = {
    "en": {
        "district": ["District", "Area", "Neighbourhood", "Location district"],
        "site": ["Code", "ID", "Venue code", "Reference No."],
        "name": ["Name", "Facility", "Venue", "Name of centre", "Location"],
        "address": [
            "Street address",
            "Address",
            "Address of venue",
            "Location",
            "Full address",
            "Site address",
        ],
        "phone": [
            "Contact",
            "Phone",
            "Tel",
            "Tel. No. of Sports Centre",
            "Telephone",
            "Local number",
            "Facility phone",
            "Direct line",
            "Telephone No. of venue",
            "Site tel.",
            "Facility Tel. No.",
        ],
        "office": [
            "Enquiry number",
            "Office phone",
            "For enquiries",
            "Enquiries during office hours",
            "Administrative line",
            "Office contact",
            "General enquiries",
            "Office tel.",
            "Information desk",
            "Enquiry Tel. No. During Office Hours",
        ],
    },
    "tc": {
        "district": ["分區", "地區", "區域", "行政區"],
        "site": ["場地代碼", "場地編號", "參考編號", "代碼"],
        "name": ["名稱", "場地", "中心名稱", "設施名稱", "場地名稱"],
        "address": ["詳細地址", "場地地址", "地址", "所在位置", "地點", "地址及位置"],
        "phone": [
            "聯絡電話",
            "場地電話",
            "電話",
            "中心電話",
            "直線電話",
            "場館電話",
            "電話號碼",
            "場內電話",
            "場地直線",
        ],
        "office": [
            "查詢電話",
            "辦公室號碼",
            "辦事處",
            "辦公時間查詢電話",
            "一般查詢",
            "行政電話",
            "辦公電話",
            "資訊查詢熱線",
            "查詢處電話",
            "辦公時間聯絡電話",
        ],
    },
}
QUESTIONS = {
    "en": {
        "address": [
            "What's the street address of {}?",
            "Where should I go to visit {}?",
            "Where can I find {}?",
            "Full address for {}, please",
            "Where is the {} located?",
            "List the location of {}.",
            "Directions to {}. Which address?",
            "Where is {} on the map?",
            "Give me the address for {}",
            "What address is listed for {}?",
            "I need to travel to {}. Where is it?",
            "{} street and number",
            "What is the exact location of {}?",
            "Where's {}?",
        ],
        "office": [
            "How do I reach the office about {}?",
            "Is there an enquiry number for {}?",
            "Contact for general enquiries at {}",
            "{} office telephone",
            "Which line do I call during office hours about {}?",
            "What is the administration phone for {}?",
            "How do I call the {} information desk?",
            "I have an enquiry about {}. What number do I ring?",
            "Who do I phone with questions about {}?",
            "Which office number is listed for {}?",
            "Enquiries about {} by phone",
            "{} contact for office calls?",
        ],
        "phone": [
            "How do I call {}?",
            "What number gets me straight through to {}?",
            "Give the local phone for {}.",
            "I need the telephone number of {}.",
            "Can I ring {} directly?",
            "{} tel",
            "How do I reach {} itself?",
            "Which phone belongs to {}?",
            "What is the direct line at {}?",
            "Contact number for {} please",
            "{} phone no.",
            "What is the telephone for {}?",
            "Give me a number to call {}",
            "Which phone number is on site at {}?",
        ],
        "district": [
            "What district is {} in?",
            "What area covers {}?",
            "Which neighbourhood includes {}?",
            "I want the district for {}.",
        ],
        "site": [
            "What is the code of {}?",
            "Find the reference number for {}",
            "Venue ID for {}?",
            "Which identifier belongs to {}?",
        ],
    },
    "tc": {
        "address": [
            "{}地址",
            "去{}要去哪？",
            "{}的位置在哪裏？",
            "請給我{}的完整地址。",
            "{}在甚麼地方？",
            "到{}應該去邊度？",
            "{}的街道地址是甚麼？",
            "{}設於哪裡？",
            "哪個地址屬於{}？",
            "我要去{}，地點在哪？",
            "可以告訴我{}的地址嗎？",
            "請提供{}地點",
            "{}詳細地址係咩？",
            "{}在哪兒？",
        ],
        "phone": [
            "請問{}的聯絡電話？",
            "我想直接打給{}。",
            "{}現場電話號碼是甚麼？",
            "直接聯絡{}要打哪個電話？",
            "{}號碼",
            "我要撥甚麼號碼才能打到{}？",
            "致電{}的電話是甚麼？",
            "{}場內直線",
            "{}電話",
            "怎樣打電話給{}？",
            "提供{}的電話號碼",
            "{}本身的電話是多少？",
            "{}聯絡方法？",
            "我想致電{}，號碼係幾多？",
        ],
        "office": [
            "打到{}辦公室應撥什麼號碼？",
            "如何查詢{}的服務？",
            "辦公時間致電哪個電話問{}的資料？",
            "{}辦事處聯絡電話？",
            "查詢{}要打甚麼電話？",
            "{}查詢電話",
            "請給我{}辦公時間的電話號碼",
            "{}服務查詢處號碼",
            "打到哪裏可以查詢{}？",
            "我想致電辦公室了解{}。",
            "有關{}的一般查詢熱線是甚麼？",
            "{}的辦公電話是多少？",
        ],
        "district": [
            "{}位於哪一個區？",
            "{}屬於哪區？",
            "{}地區",
            "請問{}所在的行政區？",
        ],
        "site": ["{}的編號是甚麼？", "請找出{}的場地代碼", "{}參考編號", "{}的代號？"],
    },
}


def substitute(q, key, other):
    def folded(v):
        return "".join(
            ch for ch in unicodedata.normalize("NFKC", v).casefold() if ch.isalnum()
        )

    align = [k for k, ch in enumerate(q) for _ in folded(ch)]
    if "".join(map(folded, q)) != letters(q):
        return None
    pos = letters(q).find(letters(key))
    if pos < 0 or not other:
        return None
    return q[: align[pos]] + other + q[align[pos + len(letters(key)) - 1] + 1 :]


def wiki(source, rng):
    for row in source:
        grid = row["grid"]
        y, x, z = row["at"]
        tag = str(row["example"])
        unique = letters(grid[y][x])
        assert unique in letters(row["prompt"])
        yield dict(
            group="wiki", tag=tag, grid=grid, label=[y, x, z], request=row["prompt"]
        )
        if row["example"] % 4 == 0:
            for _ in range(12):
                donor = rng.choice(source)
                dy, dx, _ = donor["at"]
                key = donor["grid"][dy][dx]
                request = substitute(row["prompt"], grid[y][x], key)
                if (
                    donor["id"] != row["id"]
                    and request
                    and unique not in letters(request)
                    and letters(key) not in letters(text(grid))
                ):
                    yield dict(
                        group="wiki_other",
                        tag=tag,
                        grid=grid,
                        label=None,
                        request=request,
                    )
                    break


def directory(contacts, rng):
    for lang in s.LANG:
        templates = LABELS[lang]
        for t, case in enumerate(contacts):
            key = case["fields"][lang]["name"]
            other = [
                j
                for j, r in enumerate(contacts)
                if letters(r["fields"][lang]["name"]) != letters(key)
            ]
            for n, role in enumerate(
                [
                    "phone",
                    "office",
                    "address",
                    "phone",
                    "address",
                    "office",
                    "district",
                    "site",
                ]
                * 5
            ):
                cols = ["name", "address", "phone"]
                if role == "office" or rng.random() < 0.82:
                    cols.append("office")
                for extra in ("district", "site"):
                    if role == extra or rng.random() < 0.56:
                        cols.append(extra)
                rng.shuffle(cols)
                prompts = QUESTIONS[lang][role]
                # The only unlabelled layouts have no second competing number.
                header = not (
                    "office" not in cols
                    and role in ("phone", "address")
                    and rng.random() < 0.8
                )
                grid = []
                if header:
                    labels = []
                    for field in cols:
                        labels.append(
                            rng.choice([a for a in templates[field] if a not in labels])
                        )
                    grid.append(labels)
                absent = rng.random() < 0.205
                subset = rng.sample(other, rng.randint(2, 7))
                if not absent:
                    subset[rng.randrange(len(subset))] = t
                for k in subset:
                    values = dict(contacts[k]["fields"][lang])
                    number = letters(values["phone"])
                    for _ in range(32):
                        foil = rng.choice(contacts)["fields"][lang]["phone"]
                        if letters(foil) != number:
                            break
                    assert letters(foil) != number
                    values["office"] = foil
                    grid.append([values[f] for f in cols])
                if absent and letters(key) in letters(text(grid)):
                    continue
                at = (
                    None
                    if absent
                    else [
                        subset.index(t) + int(header),
                        cols.index("name"),
                        cols.index(role),
                    ]
                )
                yield dict(
                    group="contact_" + lang,
                    grid=grid,
                    tag=f"{t}-{n}",
                    role=role,
                    label=at,
                    request=rng.choice(prompts).format(key),
                    header=header,
                    office="office" in cols,
                )


def variants(source, rng):
    def change(s):
        opts = [k for k, ch in enumerate(s) if ch.isalnum()]
        if len(opts) < 5:
            return s
        k = rng.choice(opts)
        if rng.random() < 0.4:
            return s[:k] + s[k + 1 :]
        return s[:k] + rng.choice("o0es56rn7D9X大本又王古\u25a1") + s[k + 1 :]

    for row in source:
        if row["label"] is None:
            continue
        i, j, k = row["label"]
        grid = [r[:] for r in row["grid"]]
        old = grid[i][j]
        if rng.random() < 0.52 and len(letters(old)) >= 5:
            grid[i][j] = change(old)
            if grid[i][j] != old:
                yield dict(row, grid=grid, group="change_key")
        elif row.get("header", True) and rng.random() < 0.28:
            grid[0][k] = change(grid[0][k])
            if grid[0][k] != row["grid"][0][k]:
                yield dict(row, grid=grid, group="change_label")


@lru_cache(maxsize=32768)
def code(ch):
    from equisymbol.letter_parts import marks, port
    from equisymbol.studio_ink.typeset import physical
    from radial.ilm.tokens import lexicon

    atlas = lexicon().alphabet.spelling
    glyph = marks.palette().glyphs.get(ch)
    if glyph is None:
        glyph = (
            atlas.cell(ch).anonymous()
            if ch in atlas.tiles.table
            else physical(ch) or atlas.cell(ch).anonymous()
        )
    return port.meaning(glyph) or "\ufffc", c.digest(glyph.rgba)


def main(pin):
    t, b, screen = s.begin(
        "lessons",
        [
            s.R / "lessons.py",
            s.R / "selection.py",
            s.path("edges"),
            c.check(s.A / "learning.md", PLAN),
            "equisymbol/studio_ink/typeset.py",
            "equisymbol/letter_parts/port.py",
            "equisymbol/letter_parts/marks.py",
            "radial/ilm/tokens.py",
            "models/glyph-stream/tiles/manifest.json",
        ],
        "screen",
        pin,
    )
    avoid = set(
        c.read(
            s.W / "question-fingerprints.json",
            screen["files"]["question-fingerprints.json"],
        )
    )
    official = s.lines("distinct-wiki.jsonl.gz", screen)
    contacts = s.lines("contacts.jsonl.gz", screen)
    rng = random.Random(SEED)
    base = [*wiki(official, rng), *directory(contacts, rng)]
    corpus = base + list(variants(base, rng))
    assert not any(c.digest(letters(q["request"])) in avoid for q in corpus)
    chars = sorted({ch for q in corpus for ch in q["request"] + text(q["grid"])})
    pairs = [(ch, *code(ch)) for ch in chars]
    index = str.maketrans({ch: y for ch, y, _ in pairs})
    assert all(len(ch) == len(y) == 1 for ch, y, _ in pairs)
    for q in corpus:
        q["request"] = q["request"].translate(index)
        q["grid"] = [[x.translate(index) for x in r] for r in q["grid"]]
        assert 0 < len(q["request"]) <= 4096 and 0 < len(text(q["grid"])) <= 4096
    totals = Counter(q["group"] for q in corpus)
    missing = sum(q["label"] is None for q in corpus)
    assert totals["wiki"] == screen["distinct"]
    files = {
        "lessons.jsonl.gz": c.rows(s.W / "lessons.jsonl.gz", corpus),
        "surfaces.jsonl.gz": c.rows(s.W / "surfaces.jsonl.gz", pairs),
    }
    print(totals, len(pairs), missing, flush=True)
    s.finish(
        "lessons",
        t,
        b,
        files,
        screen=pin,
        counts=totals,
        rows=len(corpus),
        negatives=missing,
        unlabelled=sum(not q.get("header", True) for q in base),
        constructed_office=sum(q.get("office", False) for q in base),
        characters=len(chars),
        opaque=sum(y != ch for ch, y, _ in pairs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
