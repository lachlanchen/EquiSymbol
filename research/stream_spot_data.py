"""Make question and title spans using only the training reference shelf."""

from __future__ import annotations
from collections import Counter, defaultdict
from array import array
import hashlib
import random
import time
import sys
import numpy as np
import torch
from safetensors.torch import save_file
from radial.stream_spot import Finder, features, INPUTS, WIDTH, LIMIT
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles
from radial.stream_shelf import normalized
from research.stream_spot_panel import PUB, HOME, BLOCK, sealed, PANEL
from research.stream_shelf import reader, scan, SHELF
from research.stream_illustrated_panel import partition
from research.stream_edition_data import bucket, wording
from research.stream_questions import HAN, available, prompt, title, subject
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

SEED = 71643
BATCH = 256
EPOCHS = 4
PLAN = PUB / "fit.md"
DATA = PUB / "preparation.json"
DIR = HOME / "data"
PIN = "a3f9ba010f3e72d7797df0faa64438de7fcb7c932130680cf3c7727d4c07ad7f"
RULE = "f34e81347d36880d2eb12a79633e25d0312263c1fc6f50b73dc8a6597141d678"
FROZEN = [
    "radial/stream_spot.py",
    "radial/stream_actions.py",
    "radial/stream_folio.py",
    "radial/stream_raster.py",
    "research/stream_spot_data.py",
    "research/stream_edition_data.py",
    "research/stream_questions.py",
    "research/stream_spot_panel.py",
    "research/stream_shelf.py",
]
TRAIN = ("fit", "dev")
GENERAL = (
    (
        "What is @?",
        "What does @ mean?",
        "What's the origin of @?",
        "Where did @ come from originally?",
        "@ meaning",
        "@",
        "@",
        "Origin of @",
        "Could you tell me the etymology of @, please?",
        "Please explain @.",
        "How did @ develop?",
        "Who can explain @ to me?",
        "I'm studying @ and want some background.",
        "What do we know about @?",
        "What does the word @ come from?",
        "Can you explain what @ means in English?",
        "I read @ just now. What is it?",
    ),
    (
        "请帮忙找一下@的解释",
        "麻烦查下@",
        "@",
        "",
        "@指的是什么？",
        "想问问@是怎么来的呢",
        "怎么理解@的意思",
        "@的解释是什么？",
        "想知道@的演变过程",
        "能否介绍@这个词",
        "@是什么来历啊？",
        "我想了解@，帮我讲讲。",
        "帮我查一下@的词源吧",
        "用英文解释一下@",
        "那个叫@的词是啥意思",
        "@这个词最初来自哪里呀",
        "查@读音",
        "@怎么读？",
    ),
)
HAN_ONLY = (
    (
        "What's the original meaning of @ in Chinese?",
        "I'd love to see how @ changed over time.",
        "What are the different historical forms of @?",
        "Can you give me the pinyin for @?",
        "Explain @ in Chinese.",
        "@ in oracle script please",
        "How do I pronounce and write @?",
    ),
    (
        "解释一下@字",
        "说说@的演化，最好给我几张图。",
        "给个@字的拼音",
        "@字的历史",
        "@字是怎么演变过来的",
        "@字的甲骨文是啥样的啊",
        "@字什么意思",
        "@这个字以前是怎么写的？",
        "麻烦你解释下@字的读音和历史写法，最好有图",
        "@字的来源是什么呢？",
        "你能讲一下@字的字源吗",
        "@字怎么念呢",
        "@字",
        "@字的繁体和篆体",
        "查下@字的演化过程",
        "@字读啥",
        "@字最早的写法是什么",
        "@的演变及读音",
        "我想问的是@字呀",
    ),
)
WHICH = (
    (("first", "second"), ("former", "latter"), ("left", "right"), ("first word", "second word")),
    (("第一", "第二"), ("前", "后"), ("左边", "右边"), ("头一", "后一")),
)
REF = (
    (
        "I see @ and #. What is the % one?",
        "@ or #? I need the %.",
        "@ and #. Tell me the meaning of the % item.",
        "Compare @ with #. Look up the %.",
        "Look up the % of the following, @ and #.",
        "@, #. What's the meaning of the %?",
        "I have two entries here, @ and #, and I'd like to read about the %.",
    ),
    (
        "@和#。我要的是%个。",
        "能帮我查查@和#中%个的意思吗",
        "@跟#，查%个",
        "说说%个字的来历，@、#。",
        "我有@和#两个，看一下%个吧",
        "有两个词，@、#。介绍%个。",
        "@，#，我选%个。",
    ),
)
JOIN = ((" ", "", " ", ", "), ("", "，", "", " "))
VIS = (
    ("the sign in my picture", "this one", "this glyph", "the supplied character", "this image"),
    ("图上的字", "图中的字", "这个汉字", "这个字", "上传的这个字"),
)
BOTH = (
    (
        "How was @ written in {x} and {y}? Please show both forms and tell me its meaning.",
        "Please tell me about @. I'd like to see {x}, then {y}, in pictures. Add the origin and how it is read.",
        "Explain @, with {x} and {y} illustrations and its Mandarin pronunciation.",
        "Tell me the story of @. Give me {x} and {y} in order, and some pinyin.",
    ),
    (
        "说一下@的读音和来源，把{x}、{y}配在旁边。",
        "@字怎么念，可以看看{x}和{y}吗？",
        "想知道@字用{x}和{y}怎么写，还有字形由来",
        "{x}和{y}的版本都给我看看，@怎么读？",
        "能说一下@字的造字过程吗，附{x}和{y}的写法。",
        "请给出@字的历史和普通话读音，再展示{x}和{y}。",
    ),
)


def repeat(p, category, split):
    if p.pictures or len(p.head) == 1 and HAN.search(p.head):
        return 10 if split == "fit" else 4
    return 4 if split == "fit" and category in ("books", "affixes") else 1


def matches(q, s, word):
    targets = []
    for start, field in [(0, q), (len(q), s or "")]:
        k = field.find(word)
        while k >= 0:
            targets.append((start + k, start + k + len(word) - 1))
            k = field.find(word, k + 1)
    if not targets:
        raise ValueError("Missing supervised substring")
    return targets


def examples(p, nums, other, rng):
    from radial.stream_edition import CAPTIONS

    focus = p.head
    chinese = len(focus) == 1 and HAN.search(focus)
    facts = list(available(p).values())
    default = rng.randrange(2)
    for j in range(nums):
        z = (default + j) % 2
        u = rng.random()
        paper = title(focus, z, rng) if rng.random() > 0.74 else focus
        if u < 0.22 and other and normalized(other) != normalized(focus):
            a, b = (focus, other) if rng.random() < 0.5 else (other, focus)
            k = int(b == focus)
            phrase = rng.choice(WHICH[z])[k]
            # Avoid reinterpreting punctuation in the actual titles as a field.
            t = rng.choice(REF[z]).replace("%", phrase).replace("@", "{a}").replace("#", "{b}")
            yield t.format(a=a, b=b), None, "competition", z
        elif u < 0.38:
            if not (p.pictures or chinese) or rng.random() < 0.45:
                field = subject(focus, z, rng, True)
                if facts:
                    q = prompt(rng.choice(facts), focus, z, rng, picture=True)
                else:
                    q = (rng.choice(GENERAL[z]) or "@").replace("@", field)
            else:
                field = rng.choice(VIS[z])
                a, b = rng.sample(list(CAPTIONS), 2)
                q = wording(field, z, "pair", (a, b), rng)
            yield q, focus, "evidence", z
        elif (p.pictures or chinese) and u < 0.66:
            a, b = rng.sample(list(CAPTIONS), 2)
            q = (
                wording(paper, z, "pair", (a, b), rng)
                if u < 0.48
                else rng.choice(BOTH[z]).format(x=CAPTIONS[a][z], y=CAPTIONS[b][z]).replace("@", paper)
            )
            yield q, None, "formation", z
        elif facts and u > 0.84:
            q = prompt(rng.choice(facts), focus, z, rng)
            yield q, None, "field", z
        else:
            q = rng.choice(HAN_ONLY[z] if chinese and rng.random() < 0.80 else GENERAL[z]) or "@"
            yield q.replace("@", paper), None, "brief", z


def epoch(row, seed):
    bins = defaultdict(list)
    for i, n in enumerate(row[:, 1].tolist()):
        bins[(n + 15) // 16].append(i)
    rng = random.Random(seed)
    calls = []
    for band, idx in sorted(bins.items()):
        if seed:
            rng.shuffle(idx)
        for start in range(0, len(idx), BATCH):
            calls.append((band * 16, idx[start : start + BATCH]))
    if seed:
        rng.shuffle(calls)
    idx = []
    bases = []
    for n, batch in calls:
        bases.append([n, len(idx), len(batch)])
        idx.extend(batch)
    assert sorted(idx) == list(range(len(row)))
    return np.asarray(idx, np.int32), np.asarray(bases, np.int32)


class Encoded:
    def __init__(self):
        self.positions = array("i")
        self.rows = array("i")
        self.valid = array("i")
        self.totals = Counter()
        self.family = set()
        self.seq = hashlib.sha256()

    def push(self, family, question, subject, word, category, kind, z, alphabet, exclusions):
        if (
            not question
            or len(question) + len(subject or "") > LIMIT
            or len(word) > WIDTH
            or h(question) in exclusions
        ):
            self.totals["filtered"] += 1
            return False
        paired = question + (subject or "")
        matches_here = matches(question, subject, word)
        self.rows.extend(
            (len(self.positions), len(paired), len(question), len(self.valid) // 2, len(matches_here))
        )
        self.positions.extend(alphabet.setdefault(g, len(alphabet)) for g in paired)
        for pair in matches_here:
            self.valid.extend(pair)
        self.seq.update(repr((family, question, subject, word)).encode() + b"\n")
        self.family.add(family)
        self.totals[category] += 1
        self.totals[kind] += 1
        self.totals[("en", "zh")[z]] += 1
        return True

    def save(self, split):
        row = np.asarray(self.rows, dtype=np.int32).reshape(-1, 5)
        valid = np.asarray(self.valid, dtype=np.int32).reshape(-1, 2)
        cells = np.asarray(self.positions, dtype=np.int32)
        assert row[-1, 0] + row[-1, 1] == len(cells)
        np.savez(DIR / (split + ".npz"), row=row, valid=valid, cells=cells)
        calls = []
        for e in range(EPOCHS if split == "fit" else 1):
            order, shape = epoch(row, SEED + e if split == "fit" else None)
            np.savez(DIR / (split + str(e) + ".npz"), order=order, shape=shape)
            calls.append(len(shape))
        return dict(
            questions=len(row),
            families=len(self.family),
            cells=len(cells),
            repeated=int(sum(row[:, -1] > 1)),
            longest=int(max(row[:, 1])),
            alternatives=int(max(row[:, -1])),
            categories=self.totals,
            applications=calls,
            raw_requests=self.seq.hexdigest(),
        )


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def palette(alphabet):
    spelling = Spellings(Tiles.load())
    letters = "".join(alphabet)
    glyphs = []
    for i in range(0, len(letters), 1024):
        x = letters[i : i + 1024].encode()
        f = spelling.render(x)
        assert spelling.bytes(f) == x
        glyphs.extend(f.cells)
    assert len(glyphs) == len(letters)
    keys = [g.digest for g in glyphs]
    assert len(set(keys)) == len(keys)
    inks = {}
    for mode in INPUTS:
        inks[mode] = features(glyphs, mode).numpy()
    np.savez(DIR / "palette.npz", **inks, chars=np.array(list(map(ord, letters)), np.int32))
    return dict(
        cells=len(glyphs),
        ink_aliases=len(letters) - len(set(map(bytes, inks["ink"]))),
        code_aliases=len(letters) - len(set(x[:6] for x in keys)),
        pixels=hashlib.sha256(b"folio/1" + bytes.fromhex("".join(keys))).hexdigest(),
    )


def pins():
    return {p: sha(p) for p in FROZEN}


def sources():
    held = read(BLOCK)
    blocked = set(held)
    held_q = {s for row in read(PANEL)["cases"] for s in row["questions"].values()}
    # Also exclude the fixed source sentences from the earlier evaluation.
    for items in read(PUB.parent / "panel.json")["samples"].values():
        for item in items["cases"]:
            held_q.update((item["question"], item["other"]))
    held_q.update(
        map(
            h,
            [
                "请解释水字的来历和读音，配上甲骨文和金文。",
                "山怎么读？请展示甲骨文和金文的原图，并解释字源。",
            ],
        )
    )
    return blocked, held_q


def prepare(pin):
    start = time.perf_counter()
    env = cpu()
    assert __debug__ and pin == PIN and sha(PLAN) == RULE and not DATA.exists()
    sealed(pin)
    blocked, held_q = sources()
    before = pins()
    DIR.mkdir(parents=True, exist_ok=False)
    parts = {k: Encoded() for k in TRAIN}
    rng = random.Random(SEED)
    bucketed = defaultdict(list)
    eligible = Counter()
    represented = Counter()
    alphabet = {}
    with reader(pictures=False):
        for i, (key, p) in enumerate(scan(SHELF / "fit.db")):
            if i % 50000 == 0:
                print(i, round(time.perf_counter() - start, 2), flush=True)
            which = partition(p, blocked)
            if not which:
                continue
            assert key == normalized(p.head)
            eligible[which] += 1
            category = bucket(p)
            pool = bucketed[which, bool(len(p.head) == 1 and HAN.search(p.head))]
            other = rng.choice(pool) if pool else ""
            pool.append(p.head)
            keep = False
            for q, s, kind, z in examples(p, repeat(p, category, which), other, rng):
                keep |= parts[which].push(p.group, q, s, p.head, category, kind, z, alphabet, held_q)
            represented[which] += keep
    assert not parts["dev"].family & parts["fit"].family and not blocked & set.union(
        *(x.family for x in parts.values())
    )
    chart = palette(alphabet)
    outcome = {k: v.save(k) for k, v in parts.items()}
    torch.manual_seed(SEED)
    net = Finder()
    save_file(net.state_dict(), DIR / "initial.safetensors")
    assert before == pins()
    receipt_data = dict(
        study=RULE,
        panel=pin,
        source=before,
        files={p.name: sha(p) for p in sorted(DIR.iterdir())},
        params=sum(p.numel() for p in net.parameters()),
        seed=SEED,
        scheduled=outcome,
        heads=eligible,
        represented=represented,
        palette=chart,
        resources=receipt(env, start),
    )
    write(DATA, receipt_data)
    print("prepared", sha(DATA), outcome["fit"]["questions"], chart)


def verify(pin):
    if not __debug__ or sha(DATA) != pin:
        raise ValueError("Wrong data seal")
    sealed(PIN)
    r = read(DATA)
    if (
        r["source"] != pins()
        or r["study"] != RULE
        or sha(PLAN) != RULE
        or any(sha(DIR / k) != v for k, v in r["files"].items())
    ):
        raise ValueError("Changed inputs to the spotter")
    return r


if __name__ == "__main__":
    prepare(sys.argv[1])
