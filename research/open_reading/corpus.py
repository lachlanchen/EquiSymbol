"""Source addressing. Only training opens the full text for use by a fit."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
import unicodedata

from . import study as s
from .study import c

EN = Path(".local/squad")
ZH = Path("../ImagizedLanguageModel/data/raw/cmrc2018")
FILES = {
    "en": {
        "train": (
            EN / "train-v1.1.json",
            "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
        ),
        "dev": (
            EN / "dev-v1.1.json",
            "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
        ),
    },
    "zh": {
        "train": (
            ZH / "cmrc2018_train.json",
            "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
        ),
        "dev": (
            ZH / "cmrc2018_dev.json",
            "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f",
        ),
    },
}
CAP = 960
SPAN = 96
CONVERSIONS = str.maketrans(
    {
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "-",
        "−": "-",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "\xad": "",
        "\u200b": "",
        "\ufeff": "",
    }
)


def clean(raw):
    value = unicodedata.normalize("NFKC", raw).translate(CONVERSIONS)
    return " ".join(
        "".join(ch for ch in value if ch.isprintable() or ch.isspace()).split()
    )


def signature(text):
    return "".join(ch for ch in clean(text).casefold() if ch.isalnum())


def normalized(text, lang):
    x = clean(text).lower()
    if lang == "en":
        x = re.sub(
            r"\b(a|an|the)\b",
            " ",
            x.translate(
                str.maketrans("", "", r"""!"#$%&'()*+,-./:;<=>?@[\]^_~{|}""" + chr(96))
            ),
        )
        return " ".join(x.split())
    if lang != "zh":
        raise ValueError(lang)
    return "".join(
        c for c in x if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def pages(lang, split="train"):
    source, pin = FILES[lang][split]
    data = c.read(source, pin)
    for a, article in enumerate(data["data"]):
        title = signature(article["title"].replace("_", " "))
        for i, para in enumerate(article["paragraphs"]):
            uid = f"{lang}-{a}-{i}"
            yield uid, title, clean(para["context"]), para["qas"]


def strings(lang):
    for _, _, p, raw in pages(lang):
        yield p
        for q in raw:
            yield clean(q["question"])


def all_locations(p, answers):
    starts = set()
    for word in answers:
        if not (1 <= len(word) <= SPAN):
            continue
        cursor = 0
        while (at := p.find(word, cursor)) >= 0:
            starts.add((at, at + len(word)))
            cursor = at + 1
    return sorted(starts)


def decode(page, item, lang):
    q = clean(item["question"])
    values = list(dict.fromkeys(clean(a["text"]) for a in item["answers"]))
    values = [x for x in values if x and normalized(x, lang)]
    locs = all_locations(page, values)
    return dict(id=str(item["id"]), q=q, gold=values, locs=locs)


def usable(d):
    return d["locs"] and signature(d["q"]) and len(d["q"]) < CAP


def disjoint(a, b, lang):
    if signature(a["q"]) == signature(b["q"]):
        return False
    if {normalized(v, lang) for v in a["gold"]} & {
        normalized(v, lang) for v in b["gold"]
    }:
        return False
    return all(j <= u or v <= i for i, j in a["locs"] for u, v in b["locs"])


def lesson(lang, stats):
    """Pair only within an identical uncut page. Long examples have their own window."""
    for uid, _, page, qa in pages(lang):
        stats["paragraphs"] += 1
        items = []
        for raw in qa:
            stats["original"] += 1
            ans = decode(page, raw, lang)
            if not usable(ans):
                stats["excluded_no_address"] += 1
                continue
            left, right = ans["locs"][0]
            space = CAP - len(ans["q"])
            if right - left > space:
                stats["excluded_width"] += 1
                continue
            if len(page) > space:
                offset = min(len(page) - space, max(0, (left + right - space) // 2))
                value = page[offset : offset + space]
                ans["locs"] = all_locations(value, ans["gold"])
                assert ans["locs"]
                stats["windowed"] += 1
                stats["kept"] += 1
                yield uid, value, [ans]
            else:
                items.append(ans)
        while items:
            first = items.pop(0)
            pair = [first]
            for i, z in enumerate(items):
                if disjoint(first, z, lang):
                    pair.append(items.pop(i))
                    stats["pairs"] += 1
                    break
            stats["kept"] += len(pair)
            yield uid, page, pair
    assert (
        stats["original"]
        == stats["kept"] + stats["excluded_no_address"] + stats["excluded_width"]
    )


class Overlap:
    """A length 47 match contains a whole aligned block of length 24.

    The anchor is a necessary condition only. Extend every hit on both sides
    to prove the complete string match. No probabilistic fingerprint.
    """

    def __init__(self, values):
        self.lookup = {}
        self.source = []
        for value in values:
            if len(value) < 47:
                continue
            j = len(self.source)
            self.source.append(value)
            for k in range(0, len(value) - 23, 24):
                self.lookup.setdefault(value[k : k + 24], []).append((j, k))

    def matches(self, query):
        if len(query) < 47:
            return False
        for i in range(len(query) - 23):
            for j, k in self.lookup.get(query[i : i + 24], ()):
                text = self.source[j]
                before = 0
                while (
                    before < min(23, i, k)
                    and query[i - before - 1] == text[k - before - 1]
                ):
                    before += 1
                if (
                    query[i - before : i - before + 47]
                    == text[k - before : k - before + 47]
                    and min(len(query) - i, len(text) - k) + before >= 47
                ):
                    return True
        return False


def glyph_grid():
    """Fit shape addresses using training text, then fill from standard inventories."""
    from equisymbol import visual_grid as v
    from research.paired_type.material import COMMON, NUMBERS, supply
    from radial.ilm.tokens import lexicon

    codec = lexicon()
    bank = codec.alphabet.spelling.tiles.table
    counts = Counter(ch for lang in s.LANG for line in strings(lang) for ch in line)
    selected = {}
    known = {v.key(x) for _, _, x in v.base.glyphs()}
    allchars = sorted(counts, key=lambda ch: (-counts[ch], ch))
    for seq in (
        COMMON + NUMBERS,
        allchars,
        supply("gb2312"),
        supply("big5"),
        sorted(ch for ch in bank if ch is not None),
    ):
        for ch in seq:
            if (
                ch in selected
                or len(ch) != 1
                or " " <= ch <= "~"
                or ch not in bank
                or not ch.isprintable()
                or ch.isspace()
            ):
                continue
            cell = codec.alphabet.spelling.cell(ch)
            if v.key(cell) in known or codec.known(cell) != ch:
                continue
            selected[ch] = 1
            known.add(v.key(cell))
            if len(selected) == v.N - 1:
                grid = v.slots(tuple(selected))
                available = selected.keys() | v.base.codes().keys()
                return grid, dict(
                    source_types=len(counts),
                    events=counts.total(),
                    types_missing=len(counts.keys() - available),
                    events_missing=sum(counts[ch] for ch in counts.keys() - available),
                )
    raise ValueError("Insufficient optical inventory")


@lru_cache(4)
def font_chars(font, index):
    from fontTools.ttLib import TTFont

    with TTFont(font, fontNumber=index) as tt:
        return {chr(i) for i, name in tt.getBestCmap().items() if name != ".notdef"}
