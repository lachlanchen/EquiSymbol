"""Author source-dependent training exercises. The runtime does not import this module."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import random
import sys
import time

import numpy as np
import orjson
from PIL import Image

from radial.stream_codec import StreamCodec, V
from radial.stream_folio import Glyph
from radial.stream_atlas import normalize, luminance
from radial.stream_local_words import Line, lexicon
from radial.stream_edition import CAPTIONS, portfolio, entry, bind_plain, bind_page
from radial.stream_shelf import normalized
from research.stream_legend import ASSETS, read, sha, write
from research.stream_questions import Fact, HISTORY, FAMILY, subject, available, prompt
from research.stream_shelf import reader, scan, SHELF
from research.stream_illustrated_panel import (
    PUBLIC,
    LOCAL,
    PANEL,
    INVENTORY,
    protect,
    partition,
    validate,
)
from research.stream_history_pairs import h, STAGES
from research.emit_stream_inline import cpu, receipt

PINS = {
    PUBLIC / "training.md": "d18a17b33c7c57942d6f15ada36df46ae6bbe76896c006ac4c27f68e9faeb4a4",
    PANEL: "37e2d2de593c755452f88ff253612ed9f8696bad915d23dd68b6685a28aad4f0",
    INVENTORY: "30a3d473d6619767f16e0a05b8b1c9cb2ae5cb26d76bac8d7d199c867ad76da5",
}
CORPUS = PUBLIC / "exercises.json"
DIR = LOCAL / "exercises"
TASKS = ["title", "pair", "single", "series", "field", "formation"]
SPLITS = ("fit", "dev")
SEED = 20261230
CODEC = ASSETS / "bytes.json"
SOURCE = [
    Path(f)
    for f in (
        "research/stream_edition_data.py",
        "research/stream_questions.py",
        "research/stream_illustrated_panel.py",
        "research/stream_history_pairs.py",
        "research/stream_shelf.py",
        "radial/stream_local_words.py",
        "radial/stream_folio.py",
        "radial/stream_edition.py",
        "radial/stream_codec.py",
        "radial/stream_shelf.py",
    )
]
DT = np.dtype(
    [
        ("start", "<u8"),
        ("prompt", "<u2"),
        ("reply", "<u2"),
        ("object", "<u4"),
        ("unique", "u1"),
        ("positions", "u1"),
        ("task", "u1"),
    ]
)

# The joint aim of an entry is to keep both the shape and the reading when
# a real source supplies them. A mnemonic is identified as a mnemonic.
FORM = (("glyph-origin", "glyph origin"), ("hanziyuan", "analysis"), ("make-me-a-hanzi", "hint"))
INTRO = (
    (
        "Can you illustrate the history of @?",
        "I am studying @.",
        "Which character is @?",
        "Show me how @ developed.",
        "What do you know about @?",
        "How did @ evolve?",
        "Illustrate @ for me.",
        "Where did @ come from?",
    ),
    (
        "@的演变",
        "我想了解@的字形。",
        "请问@的来历是什么？",
        "能给我讲讲@的字源吗？",
        "帮我看看@。",
        "@是哪个字？",
        "介绍一下@。",
        "@的字形是怎么变化的？",
    ),
)
READING = (
    (
        "Include the modern form and Mandarin with the tone.",
        "Give its current spelling and pinyin.",
        "Write the character and its pinyin with tone marks.",
        "I need the name and the tone-marked reading.",
        "Identify the sign and pronounce it.",
    ),
    (
        "给出现代字和拼音。",
        "写明现在的汉字及带声调的拼音。",
        "标出汉字及读音。",
        "写出字和普通话拼音。",
        "请给汉字注音，拼音要带声调。",
    ),
)
ORIGINS = (
    (
        "Explain its origin in English.",
        "How was it formed?",
        "Then explain where it came from, in English.",
        "Include the dictionary's explanation.",
        "Cite an account of its formation.",
    ),
    (
        "用英语说明来历。",
        "再用英文说说造字原理。",
        "请附上英文的字源介绍。",
        "引用一条构形解释。",
        "简要介绍这个字的起源。",
    ),
)
ORDERS = (
    (
        "Show the {a} drawing and then the {b} drawing.",
        "Images in this order, {a}, {b}.",
        "Give one picture each, first {a} and finally {b}.",
        "Put the {a} form before the {b} form.",
        "Include {a} followed by {b}, using both pictures.",
        "I need two illustrations. Start with {a} and finish with {b}.",
        "Draw {a}, then {b}.",
    ),
    (
        "各给一张图，先{a}，后{b}。",
        "附图按{a}、{b}排列。",
        "请先展示{a}，然后给出{b}的字形。",
        "要两张图。第一张{a}，第二张{b}。",
        "按顺序给我{a}和{b}的写法。",
        "能依次展示{a}、{b}吗？",
        "先给{a}的图，再给{b}的图。",
    ),
)
ALIASES = {
    "oracle": (("oracle-bone script", "oracle bones"), ("甲骨文", "甲骨文字")),
    "bronze": (("bronze inscriptions", "bronze"), ("金文", "钟鼎文")),
    "seal": (("seal", "small seal script"), ("篆书", "小篆")),
    "clerical": (("clerical", "clerical writing"), ("隶书", "隸書")),
    "spring_autumn": (("Spring and Autumn script",), ("春秋文字", "春秋时期")),
    "warring_states": (("Warring States script",), ("战国文字", "战国时期")),
}


@dataclass(frozen=True)
class Exercise:
    subject: str | None
    question: str
    kind: str
    answer: Line
    images: tuple
    language: int
    used: tuple
    facts: tuple


def sections(page, order, complete=True):
    for source, field in order:
        for j, s in enumerate(page.sections, 1):
            if (
                s["source"] == source
                and s["head"] == page.head
                and s["facts"].get(field)
                and (not complete or field not in s["abridged"])
            ):
                yield Fact(field, s["facts"][field], j, s["source"], s["title"], field in s["abridged"])


def references(page):
    tone = next(sections(page, (("unihan", "Mandarin"),)), None)
    origin = next(sections(page, FORM), None)
    meaning = next(
        sections(
            page,
            (
                ("unihan", "definition"),
                ("hanziyuan", "original meaning"),
                ("make-me-a-hanzi", "definition"),
            ),
        ),
        None,
    )
    return tone, origin, meaning


def event(name, z, rng):
    return CAPTIONS[name][z] if rng.random() < 0.8 else rng.choice(ALIASES[name][z])


def wording(what, z, kind, desired, rng):
    if kind == "single":
        text = rng.choice(
            ("Show one picture of @ in {a}.", "Can I see the {a} form of @?", "@ in {a} with an image")
            if not z
            else ("请给我一幅@的{a}图片。", "@用{a}怎么写？", "想看@的{a}。")
        )
        return text.format(a=event(desired[0], z, rng)).replace("@", what)
    if kind == "series" and rng.random() < 0.68:
        return rng.choice(HISTORY[z]).replace("@", what)
    a = rng.choice(INTRO[z]).replace("@", what)
    b = rng.choice(READING[z])
    if kind == "pair":
        c = rng.choice(ORDERS[z]).format(a=event(desired[0], z, rng), b=event(desired[1], z, rng))
    else:
        c = ("Illustrate all forms in historical order.", "把收录的各个时期的字形按时间排列。")[z]
    d = rng.choice(ORIGINS[z])
    parts = ([a, b, c, d], [a, b, c, d], [a, c, b, d], [a, d, c], [a, c])[rng.randrange(5)]
    return (" " if not z else "").join(parts)


def illustrated(p, pictures, rng):
    if not pictures:
        return
    tone, origin, meaning = references(p)
    stages = tuple(s["stage"] for s in pictures)
    choices = [(a, b) for a in stages for b in stages if a != b]
    rng.shuffle(choices)
    cases = []
    # Always include opposite directions for the same editions.
    if choices:
        pairs = list(dict.fromkeys(tuple(sorted(t)) for t in choices))
        for j in range(4):
            a, b = pairs[j % len(pairs)]
            cases.extend([("pair", (a, b)), ("pair", (b, a))])
    cases.extend([("single", (rng.choice(stages),)), ("series", stages)])
    cases.append(("series", stages) if len(stages) > 1 else ("single", stages))
    initial = rng.randrange(2)
    for i, (kind, requested) in enumerate(cases):
        z = (i // 2 + initial + i) % 2
        shown = rng.random() < 0.62
        who = subject(p.head, z, rng, shown)
        q = wording(who, z, kind, requested, rng)
        visible = list(pictures)
        if rng.random() < 0.65:
            rng.shuffle(visible)
        owners = {s["stage"]: j for j, s in enumerate(visible)}
        facts = []
        msg = [p.head]
        if tone and kind != "single":
            msg.append(" " + tone.quote())
            facts.append(tone)
        for tag in requested:
            msg.extend(("\n" + CAPTIONS[tag][z] + " ", owners[tag]))
        if kind != "single":
            if kind == "series" and meaning:
                facts.append(meaning)
                msg.append("\n" + meaning.quote())
            if origin:
                facts.append(origin)
                label = {"hint": "Mnemonic", "glyph origin": "Origin", "analysis": "Analysis"}[
                    origin.field
                ]
                msg.append("\n" + label + " — " + origin.quote())
            elif kind != "series" and meaning:
                facts.append(meaning)
                msg.append("\n" + meaning.quote())
        yield Exercise(
            p.head if shown else None,
            q,
            kind,
            Line(tuple(msg)),
            tuple(visible),
            z,
            requested,
            tuple(facts),
        )


def field_examples(p, pictures, rng):
    facts = available(p)
    complete = [f for f in facts.values() if not f.abridged]
    if not complete:
        return
    taken = []
    for j in range(2):
        z = rng.randrange(2)
        seen = rng.random() < 0.4
        if j == 1 and all(k in facts and not facts[k].abridged for k in ("origin", "parts")):
            q = rng.choice(FAMILY[z]).replace("@", subject(p.head, z, rng, seen))
            both = tuple(facts[k] for k in ("parts", "origin"))
            yield Exercise(
                p.head if seen else None,
                q,
                "formation",
                Line(tuple(f.quote() + ("\n" if i == 0 else "") for i, f in enumerate(both))),
                pictures,
                z,
                (),
                both,
            )
            return
        candidates = [s for s in complete if s not in taken]
        if not candidates:
            break
        priority = [
            v
            for v in candidates
            if v.field
            in (
                "Mandarin",
                "analysis",
                "definition",
                "origin",
                "entry",
                "parts",
                "prefix",
                "suffix",
                "paragraph",
                "meaning",
                "base",
                "root form",
                "glyph origin",
                "說文",
            )
        ]
        f = rng.choice(priority if priority and rng.random() < 0.8 else candidates)
        taken.append(f)
        q = prompt(f, p.head, z, rng, picture=seen)
        yield Exercise(p.head if seen else None, q, "field", Line((f.quote(),)), pictures, z, (), (f,))


def bucket(p):
    sources = {s["source"] for s in p.sections}
    for name, group in (
        ("books", ("ayto", "jin-affix", "jin-root", "jin-root-parts", "jin-affix-parts", "oracle-epub")),
        ("affixes", ("root-family", "english-affix", "morpheme", "graph-graph")),
        (
            "han",
            (
                "unihan",
                "hanziyuan",
                "duan",
                "glyph-origin",
                "make-me-a-hanzi",
                "shuowen",
                "phonetic-series",
                "usage",
                "lineage",
            ),
        ),
        ("history", ("english-history",)),
        ("structure", ("english-formation",)),
    ):
        if sources.intersection(group):
            return name
    return "use"


def sample(blocked):
    # Select without reading a generated answer. Balance scarce books against large English lists.
    pools = defaultdict(list)
    inventory = {z: Counter() for z in SPLITS}
    for key, p in scan(SHELF / "fit.db"):
        z = partition(p, blocked)
        if z is None:
            continue
        inventory[z]["records"] += 1
        if key != normalized(p.head):
            raise ValueError("Inconsistent name")
        if not portfolio(p):
            section = bucket(p)
            pools[z, section].append((h("printed/" + key), key))
        else:
            inventory[z]["usable_illustrated"] += 1
    supply = read(INVENTORY)
    if any(inventory[z]["records"] != supply["counts"][z]["records"] for z in SPLITS):
        raise ValueError("Inventory mismatch")
    selected = set()
    for (part, k), v in pools.items():
        n = {
            "books": 3500,
            "affixes": 1500,
            "han": 4000,
            "history": 5000,
            "structure": 1600,
            "use": 784,
        }[k]
        top = n if part == "fit" else (n + 15) // 16
        selected.update(key for _, key in sorted(v)[:top])
    return selected, inventory


def exercises(p, fields):
    rng = random.Random(int(h("new-edition/" + p.head)[:16], 16))
    pics = portfolio(p)
    if pics:
        yield from illustrated(p, pics, rng)
    if fields:
        yield from field_examples(p, pics, rng)


def bind(lookup, page, e):
    question = bind_plain(lookup, e.question, e.subject, page.head, title=True)
    value = bind_page(lookup, e.question, entry(page, e.images), e.answer)
    if len(question.target) > 96 or len(value.target) > 256 or max(question.length, value.length) > 1024:
        return None
    if len(question.prompt) + 95 > 1024 or len(value.prompt) + 255 > 1024:
        return None
    return question, value


class Material:
    def __init__(self, part, excluded):
        self.part = part
        self.idx = []
        self.objects = []
        self.inks = []
        self.tiles = {}
        self.keys = {}
        self.written = 0
        self.binding = {}
        self.excluded = excluded
        self.groups = set()
        self.count = defaultdict(Counter)
        self.fp = (DIR / (part + ".u16")).open("wb")
        self.ledger = (DIR / (part + ".jsonl")).open("wb")

    def picture(self, shelf, item):
        a = item["sha"]
        if a not in self.keys:
            png = shelf.picture(item)
            with Image.open(BytesIO(png)) as im:
                g = Glyph.from_image(im)
            if g.digest in self.excluded:
                raise ValueError("Annotated image intersects a protected source")
            idx = self.tiles.setdefault(g.digest, len(self.tiles))
            if idx == len(self.inks):
                self.inks.append(normalize(luminance(g)))
            self.keys[a] = (idx, g.digest, h(png))
        return self.keys[a]

    def push(self, record, bucket, addresses):
        base = len(self.objects)
        self.objects.extend(addresses)
        row = (*record.prompt, *record.target)
        if max(row) >= V + len(addresses):
            raise ValueError("Unbound address")
        self.fp.write(np.asarray(row, dtype="<u2").tobytes())
        self.idx.append(
            (
                self.written,
                len(record.prompt),
                len(record.target),
                base,
                len(addresses),
                len(record.positions),
                TASKS.index(bucket),
            )
        )
        self.written += len(row)

    def include(self, shelf, page, e, records):
        title, answer = records
        self.groups.add(page.group)
        pics = [self.picture(shelf, m) for m in e.images]
        if answer.objects != tuple(range(len(pics))):
            raise ValueError("Changed order")
        if len(set(p[0] for p in pics)) != len(pics):
            self.count["dropped"]["repeated_drawing"] += 1
            return
        self.push(title, "title", [])
        self.push(answer, e.kind, [p[0] for p in pics])
        self.count["exercises"][e.kind] += 1
        self.count["question"][("en", "zh")[e.language]] += 1
        self.count["form"]["subject" if e.subject else "direct"] += 1
        self.count["requested"].update(e.used)
        self.count["target_fields"].update(f.field for f in e.facts)
        self.count["target_sources"].update(f.source for f in e.facts)
        self.count["visible_sources"].update(s["source"] for s in page.sections)
        self.ledger.write(
            orjson.dumps(
                dict(
                    group=page.group,
                    head=page.head,
                    subject=e.subject,
                    question=e.question,
                    kind=e.kind,
                    order=[r["stage"] for r in e.images],
                    images=pics,
                    page=h(page.text()),
                    accepted=e.answer.pieces,
                    requested=e.used,
                    fields=[(f.field, f.section) for f in e.facts],
                )
            )
            + b"\n"
        )

    def finish(self):
        self.ledger.close()
        self.fp.close()
        idx = np.asarray(self.idx, dtype=DT)
        if len(idx) % 2 or not len(self.tiles):
            raise ValueError("Lost examples")
        np.save(DIR / (self.part + ".npy"), idx)
        np.asarray(self.objects, dtype="<u4").tofile(DIR / (self.part + ".u32"))
        np.save(DIR / (self.part + ".ink.npy"), np.stack(self.inks))
        write(DIR / (self.part + ".tile.json"), self.tiles)
        return dict(
            pairs=int(len(idx) // 2),
            separate_frames=int(len(idx)),
            character_pieces_and_images=self.written,
            labelled_actions=int(idx["reply"].sum()),
            image_inputs=int(idx["positions"].sum()),
            maximum_prompt=int(idx["prompt"].max()),
            maximum_target=int(idx["reply"].max()),
            tiles=len(self.tiles),
            families=len(self.groups),
            tables=self.count,
            tasks={k: int(v) for k, v in zip(TASKS, np.bincount(idx["task"]))},
        )


class Schedule:
    def __init__(self, part):
        if part not in SPLITS:
            raise ValueError("Unknown partition")
        self.idx = np.load(DIR / (part + ".npy"), allow_pickle=False)
        self.ids = np.memmap(DIR / (part + ".u16"), mode="r", dtype="<u2")
        self.bank = np.memmap(DIR / (part + ".u32"), mode="r", dtype="<u4")
        self.lengths = self.idx["prompt"] + self.idx["reply"] - 1
        self.part = part
        assert self.lengths.max() <= 1024

    def groups(self, epoch):
        rng = np.random.default_rng(SEED + epoch)
        groups = []
        for drawing in (False, True):
            where = np.flatnonzero((self.idx["unique"] > 0) == drawing)
            if epoch:
                rng.shuffle(where)
            order = where[np.argsort(self.lengths[where] // 16, kind="stable")]
            groups.extend(order[i : i + 32] for i in range(0, len(order), 32))
        if epoch:
            rng.shuffle(groups)
        return groups

    def seal(self, epoch):
        groups = self.groups(epoch)
        rows = np.concatenate(groups)
        assert (np.sort(rows) == np.arange(len(self.idx))).all()
        return dict(
            updates=len(groups),
            digest=h(b"".join(np.asarray([len(g), *g], dtype="<u4").tobytes() for g in groups)),
            padded_actions=sum(int((self.lengths[g].max() + 7) // 8 * 8 * len(g)) for g in groups),
        )

    def chunks(self, g):
        n = int((self.lengths[g].max() + 7) // 8 * 8)
        size = 8192 // n
        for i in range(0, len(g), size):
            yield g[i : i + size]


def bindings():
    return {str(p): sha(p) for p in [*SOURCE, *PINS, CODEC]}


def confirm(seal):
    if sha(CORPUS) != seal or any(sha(f) != d for f, d in PINS.items()):
        raise ValueError("Unverified exercise archive")
    x = read(CORPUS)
    if x["files"] != bindings() or any(sha(DIR / k) != d for k, d in x["archive"].items()):
        raise ValueError("Changed production material")
    return x


def prepare(pin):
    cg = cpu()
    t = time.perf_counter()
    if pin != sha(PUBLIC / "training.md") or any(sha(f) != d for f, d in PINS.items()):
        raise ValueError("Changed pretraining designation")
    if DIR.exists() or CORPUS.exists() or STAGES != CAPTIONS:
        raise ValueError("Require a new archive and unchanged stages")
    files = bindings()
    panel = validate(PINS[PANEL])
    forbidden = set()
    for s in panel["samples"].values():
        for e in s["cases"]:
            forbidden.update(e.get(k) for k in ("question", "other", "direct") if k in e)
    bad, rasters = protect(PINS[PANEL])
    sampled, recount = sample(bad)
    print("selected", len(sampled), recount, len(bad), flush=True)
    DIR.mkdir()
    m = {p: Material(p, rasters) for p in SPLITS}
    lookup = lexicon(StreamCodec.load(CODEC))
    dev = []
    with reader() as shelf:
        for key, page in scan(SHELF / "fit.db"):
            z = partition(page, bad)
            if z is None or (key not in sampled and not page.pictures):
                continue
            for i, e in enumerate(exercises(page, key in sampled)):
                if h(e.question) in forbidden:
                    raise ValueError("Repeated a held question")
                records = bind(lookup, page, e)
                if records is None:
                    m[z].count["dropped"]["length"] += 1
                elif z == "dev":
                    dev.append((h(f"dev-priority/{key}/{i}"), key, i))
                else:
                    m[z].include(shelf, page, e, records)
        for _, key, i in sorted(dev)[:2048]:
            p = shelf.lookup(key)
            if p is None or partition(p, bad) != "dev":
                raise ValueError("Wrong calibration page")
            e = list(exercises(p, key in sampled))[i]
            m["dev"].include(shelf, p, e, bind(lookup, p, e))
    counts = {z: m[z].finish() for z in SPLITS}
    if set(m["fit"].groups).intersection(m["dev"].groups) or files != bindings():
        raise ValueError("Overlapping partitions or source mutation")
    shared = len(set(m["fit"].tiles).intersection(m["dev"].tiles))
    archive = {f.name: sha(f) for f in DIR.iterdir()}
    orders = {z: [Schedule(z).seal(i) for i in ([1, 2, 3] if z == "fit" else [0])] for z in SPLITS}
    write(
        CORPUS,
        dict(
            files=files,
            archive=archive,
            seed=SEED,
            counts=counts,
            recount=recount,
            dev_pool=len(dev),
            index=recount["fit"]["records"],
            shared_dev_images=shared,
            orders=orders,
            forbidden_prompt_count=len(forbidden),
            cost=receipt(cg, t),
        ),
    )
    print("exercises", sha(CORPUS), counts["fit"]["pairs"], counts["dev"]["pairs"], orders)


if __name__ == "__main__":
    prepare(sys.argv[1])
