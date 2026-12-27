"""Enroll new document pairs. Do not touch any states, predictions or test file."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
import re
import unicodedata as ud
from fontTools.ttLib import TTFont
from research.twin_print import draw
from . import study as g
from .study import c, s


def norm(v):
    return re.sub(r"[\W_]+", "", ud.normalize("NFKC", v).casefold())


def pieces(v):
    return {v[i : i + 47] for i in range(len(v) - 46)}


def compact(v):
    return re.sub(r"\s+", "", v)


@lru_cache(None)
def printable(ch):
    if ch.isspace():
        return True
    if not supported(ord(ch)):
        return False
    try:
        tile = draw.tile(ch, s.STYLES[1])
    except ValueError:
        return False
    return tile.getextrema()[0] < 255


@lru_cache(None)
def screen():
    with TTFont(g.MING, fontNumber=0) as ming, TTFont(
        s.FONT_ROOT / "opentype/noto/NotoSansCJK-Regular.ttc", fontNumber=2
    ) as sans:
        return frozenset(ming.getBestCmap()) & frozenset(sans.getBestCmap())


def supported(n):
    return n in screen() and not ud.category(chr(n)).startswith("C")


def trim(text, left, right):
    while left < right and text[left].isspace():
        left += 1
    while left < right and text[right - 1].isspace():
        right -= 1
    return left, right


def address(p, q):
    if str(q.get("is_impossible")).lower() != "false":
        return None
    sites = Counter()
    annotations = q.get("answers") or []
    for a in annotations:
        idx = a.get("answer_start")
        val = a.get("text") or ""
        if not str(idx).isdecimal() or norm(val) in {
            "",
            "yes",
            "no",
            "true",
            "false",
            "unknown",
            "unanswerable",
            "是",
            "否",
            "无法回答",
            "不能回答",
            "无答案",
            "不详",
            "布尔",
        }:
            continue
        idx = int(idx)
        if p[idx : idx + len(val)] == val:
            lo, r = trim(p, idx, idx + len(val))
            sites[lo, r] += 1
    if not sites:
        return None
    (lo, r), hits = sites.most_common(1)[0]
    if hits * 2 < len(annotations) or sum(k == hits for k in sites.values()) != 1:
        return None
    body = compact(p[lo:r])
    text = compact(p)
    if not 0 < len(body) <= 96 or text.find(body) != text.rfind(body):
        return None
    return lo, r


def pair(p, old):
    raw = p["context"]
    questions = []
    for q in p["qas"]:
        text = q["question"]
        if not norm(text) or norm(text) in old or len(compact(text)) > 64:
            continue
        loc = address(raw, q)
        if loc is not None and all(map(printable, text)):
            questions.append((text, q["id"], *loc))
    for a, b in combinations(questions, 2):
        if norm(a[0]) == norm(b[0]) or not (a[3] <= b[2] or b[3] <= a[2]):
            continue
        return a, b
    return None


def old_sources(dev, train, ledger, ground, prior):
    documents = set()
    paragraphs = set()
    questions = set()
    fragments = set()

    def record(body, qs):
        text = norm(body)
        paragraphs.add(text)
        fragments.update(pieces(text))
        questions.update(norm(q) for q in qs)

    for d in train:
        documents.add(d["caseid"])
        for p in d["paragraphs"]:
            record(p["context"], [q["question"] for q in p["qas"]])
    for d in prior:
        for p in d["paragraphs"]:
            record(p["context"], [q["question"] for q in p["qas"]])
    old = set()
    for r in ledger:
        if r["lang"] == "zh":
            d = dev[r["d"]]
            assert r["group"] == d["caseid"]
            p = d["paragraphs"][r["p"]]
            # Include the old rendered text and its original publisher source.
            record(p["context"], r["qs"])
            old.add(r["group"])
        record(r["text"], r["qs"])
    assert len(old) == 128
    documents.update(old)
    bytext = {r["passage"] for r in ground if r["corpus"] == "cjrc-zh"}
    found = {d["caseid"] for d in dev if d["paragraphs"][0]["context"] in bytext}
    assert len(found) == len(bytext) == 27
    documents.update(found)
    for r in ground:
        record(r["passage"], [q["question"] for q in r["questions"]])
    return documents, paragraphs, questions, fragments


def main():
    t, b = g.begin("reservation", g.R / "reserve.py", "research/twin_print/draw.py")
    c.verify(g.SOURCE)
    b.update(g.SOURCE)
    b.update(s.fonts())
    train = c.read(g.TRAIN)["data"]
    dev = c.read(g.DEV)["data"]
    assert len(dev) == len({d["caseid"] for d in dev}) == 1000 and all(
        len(d["paragraphs"]) == 1 for d in dev
    )
    ah = c.read(g.EXT)["files"][g.LEDGER.name]
    bh = c.read(s.BIPAR / "data.json")["bindings"][str(s.TRAIN)]
    b.update({str(g.LEDGER): ah, str(s.TRAIN): bh})
    sources = old_sources(
        dev,
        train,
        list(c.consume(g.LEDGER, ah)),
        c.read(g.PAN),
        c.read(s.TRAIN, bh)["data"],
    )
    documents, paragraphs, questions, fragments = sources
    print("exclusions indexed", list(map(len, sources)), flush=True)
    counts = Counter()
    all_data = []
    held = set()
    used = set()
    seen = set()
    chosen = set()
    for d in sorted(dev, key=lambda d: c.digest("screenglass-2027/" + d["caseid"])):
        p = d["paragraphs"][0]
        text = p["context"]
        x = norm(text)
        cause = norm(p["casename"])
        if d["caseid"] in documents:
            counts["document"] += 1
        elif len(compact(text)) > 560 or not x or not cause:
            counts["bounds"] += 1
        elif x in paragraphs or not pieces(x).isdisjoint(fragments):
            counts["shared_with_prior"] += 1
        elif not all(map(printable, text)):
            counts["font"] += 1
        elif (items := pair(p, questions)) is None:
            counts["pair"] += 1
        elif cause in held:
            counts["cause"] += 1
        elif (
            x in seen
            or not pieces(x).isdisjoint(used)
            or any(norm(q[0]) in chosen for q in items)
        ):
            counts["repeated"] += 1
        elif len(all_data) == 64:
            counts["limit"] += 1
        else:
            i = len(all_data)
            all_data.append(
                dict(
                    i=i,
                    rank=c.digest("screenglass-2027/" + d["caseid"]),
                    source=d["caseid"],
                    p=text,
                    cause=cause,
                    questions=[
                        dict(text=a, id=k, left=lo, right=r) for a, k, lo, r in items
                    ],
                )
            )
            held.add(cause)
            seen.add(x)
            used.update(pieces(x))
            chosen.update(norm(q[0]) for q in items)
            counts["selected"] += 1
    assert sum(counts.values()) == len(dev) and len(chosen) == len(all_data) * 2
    bank = c.rows(g.W / "addresses.gz", all_data)
    view = c.rows(
        g.W / "pages.gz",
        (
            dict(
                i=d["i"], passage=d["p"], questions=[q["text"] for q in d["questions"]]
            )
            for d in all_data
        ),
    )
    public = [
        dict(
            rank=d["rank"],
            passage=c.digest(d["p"]),
            questions=[c.digest(q["text"]) for q in d["questions"]],
        )
        for d in all_data
    ]
    print("qualified", dict(counts), flush=True)
    g.publish(
        "reservation",
        t,
        b,
        documents=len(dev),
        counts=counts,
        eligible=len(all_data) >= 32,
        cases=public,
        files={"addresses.gz": bank, "pages.gz": view},
    )


if __name__ == "__main__":
    main()
