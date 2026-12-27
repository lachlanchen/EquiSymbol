"""Rebuild the two-image presentations and reserve the hidden canonical answers.

The legacy sources and the new pages both use the same measured Baidu schedule.
Keep a separate physical dictionary for screening. Its addresses do not reach
either the model or the released bank.
"""

from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
import unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from . import study as o
from .study import c, s

FONT = s.FONT_ROOT / next(iter(s.FONTS))


@lru_cache(None)
def face():
    f = c.check(FONT, s.FONTS[next(iter(s.FONTS))])
    with TTFont(f, fontNumber=2) as handler:
        letters = set(handler.getBestCmap())
    return ImageFont.truetype(str(f), 26, index=2), letters


@lru_cache(32768)
def bitmap(ch):
    font, letters = face()
    if ch.isspace() or unicodedata.category(ch) == "Cf":
        return bytes(128)
    if ord(ch) not in letters:
        raise ValueError("No font match")
    im = Image.new("L", (32, 32), 255)
    d = ImageDraw.Draw(im)
    d.text(
        ((32 - d.textlength(ch, font=font)) / 2, 26), ch, font=font, fill=0, anchor="ls"
    )
    raw = np.packbits(np.asarray(im) < 128, bitorder="big").tobytes()
    if not any(raw):
        raise ValueError("Blank printed cell")
    return raw


def paint(text):
    return b"".join(bitmap(ch) for ch in text)


def frames(raw):
    assert len(raw) % 128 == 0
    return (raw[i : i + 128] for i in range(0, len(raw), 128))


def normalized(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum()
    )


def retrieve(question, documents):
    key = normalized(question)
    pairs = {key[i : i + 2] for i in range(len(key) - 1)}
    chars = set(key)
    best, score = None, 0.0
    for d, doc in enumerate(documents):
        for k, p in enumerate(doc["paragraphs"][:12]):
            for offset in range(0, min(1024, len(p)), 160):
                part = p[offset : min(offset + 224, 1024)]
                if len(part) < 12:
                    break
                seq = normalized(part)
                value = (
                    3 * len({seq[j : j + 2] for j in range(len(seq) - 1)} & pairs)
                    + len(set(seq) & chars)
                ) / (12 + len(seq)) ** 0.26
                if value > score:
                    best, score = (part, d, k, offset), value
                if offset + 224 >= min(len(p), 1024):
                    break
    return best


def old(name):
    meta = c.read(o.OLD / "preparation.json", o.PINS[o.OLD / "preparation.json"])[name]
    root = o.OLD / name

    def at(key):
        return c.check(root / key, meta["files"][key])

    tiles = np.load(at("pixels.npy"), allow_pickle=False)

    def parts(which):
        with np.load(at(which + ".npz"), allow_pickle=False) as f:
            z = f["offsets"]
            assert z[0] == 0 and z[-1] == len(f["cells"])
            x = tiles[f["cells"]]
            return [x[a:b].tobytes() for a, b in zip(z, z[1:])]

    sources = c.read(at("sources.json"))
    assert len(sources) == meta["records"]
    return zip(
        sources, parts("passages"), parts("questions"), parts("answers"), strict=True
    )


def identity(member, row):
    return member.split("/")[-1].split(".")[0] + "/" + str(row["question_id"])


def raw_dev():
    with ZipFile(o.DU) as z:
        for collection in ("search", "zhidao"):
            member = f"raw/devset/{collection}.dev.json"
            with z.open(member) as fd:
                for i, line in enumerate(fd):
                    yield member, i, c.orjson.loads(line)


def additional(book):
    initial = list(old("development"))
    assert len(initial) == 571
    index = {(x["member"], x["line"]): i for i, (x, *_) in enumerate(initial)}
    assert len(index) == len(initial)
    candidates = []
    joined = {}
    original_ids = set()
    prior_q = set()
    care = Counter()
    for member, loc, row in raw_dev():
        care["checked"] += 1
        key = identity(member, row)
        q = row["question"].strip()
        if (member, loc) in index:
            j = index[member, loc]
            meta, picture, query, answer = initial[j]
            p = row["documents"][meta["doc"]]["paragraphs"][meta["paragraph"]][
                meta["start"] : 1024
            ][:224]
            assert (
                paint(p) == picture
                and paint(q) == query
                and str(row["question_id"]) == meta["question_id"]
            )
            original_ids.add(key)
            prior_q.add(normalized(q))
            alternatives, _ = references(row)
            assert answer in alternatives
            joined[j] = (
                meta["kind"],
                picture,
                query,
                answer,
                alternatives,
                dict(member=member, line=loc, **{"id": key}),
            )
            continue
        if (
            row["question_type"] not in ("DESCRIPTION", "ENTITY")
            or not 3 <= len(q) <= 80
            or not normalized(q)
        ):
            continue
        if not any(1 <= len(a.strip()) <= 48 for a in row["answers"]):
            continue
        rank = c.digest("reading-on/v1/" + key)
        candidates.append((rank, member, loc, key, q, row))
    assert len(joined) == len(initial) and len(original_ids) == len(initial)
    seen = set(original_ids)
    chosen = set(prior_q)
    for i in range(len(initial)):
        yield ("historic", i, *joined[i])
    n = 0
    for rank, member, loc, key, q, row in sorted(candidates):
        if n == 512:
            break
        care["ranked_examined"] += 1
        text = normalized(q)
        if key in seen or text in chosen:
            care["repeat_question"] += 1
            continue
        found = retrieve(q, row["documents"])
        if not found:
            care["no_passage"] += 1
            continue
        p, d, k, start = found
        try:
            picture = paint(p)
            query = paint(q)
        except ValueError:
            care["unprintable_input"] += 1
            continue
        alternatives, answer = references(row)
        if not answer:
            care["unprintable_answer"] += 1
            continue
        if book.rejects(picture, query):
            care["shared_input"] += 1
            continue
        chosen.add(text)
        seen.add(key)
        meta = dict(
            member=member, line=loc, id=key, rank=rank, doc=d, paragraph=k, start=start
        )
        yield (
            "additional",
            n,
            "unselected",
            picture,
            query,
            answer,
            alternatives,
            meta,
        )
        n += 1
    book.screen = care
    assert n >= 256


def references(row):
    alternatives = []
    answer = None
    for item in row["answers"]:
        text = item.strip()
        if not text:
            continue
        try:
            painted = paint(text)
        except ValueError:
            continue
        if len(text) <= 48 and answer is None:
            answer = painted
        if painted not in alternatives:
            alternatives.append(painted)
    return alternatives, answer
