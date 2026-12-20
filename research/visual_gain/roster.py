"""Disjoint calibration requests and a later translation test.

Read only source and refA elements from the official XML. No translation
submitted to WMT or system identifier is a model input.
"""

from collections import Counter
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import sys
import xml.etree.ElementTree as XML
import numpy as np
import orjson

from equisymbol.visual_dialogue import ink
from research.visual_dialogue import common as c, corpus as train
from research.visual_retention import selection as general
from research.illustrated_guide import choose as guide

E = c.BASE / "visual-gain"
W = c.HOME / "visual-gain"
R = Path("research/visual_gain")
DATA = W / "data"
PLAN = "47c7fcda4c4c41415ac54234f872074634b0c7409da7f3c075f1495ad52d7504"
SCHEME = "7dd70c77b4fe91047eb85de487a1f5c404e4290ce44589f7b11f64f559bead28"
CALIBRATION = "2ce318888d859f7f13a87c11b5bf0a06a368e3361e774f102b56986686ae1d37"
PANEL = "27ece977721b7e78f163ac923c476e43742deae3d1e9226645bd8750ca60ed45"
GUIDE = "6ce1f7e44d878f8e985cc23334b2abb71a8eabb09a59391c3f596f646a882147"
TEST = {
    "en": "3e6725e3a4121e60c2c9a472f80a992eceeed76a614dae450162834d7edd4cc8",
    "zh": "6ffa7af15cdeb20aa7eb1e2e35b299773f313247fe94ca75fa89609232bafabb",
}
TAGS = {"news": 384, "ted": 192, "opus": 192}
LIMIT = {
    "wmt23": 256,
    "translate": 256,
    "book": 160,
    "reading": 96,
    "science": 96,
    "charts": 96,
    "dialogue": 192,
}
SEED = 1200371


def direction(src):
    return "zh" if src == "en" else "en"


def path(src):
    return W / "wmt23" / f"wmttest2023.{src}-{direction(src)}.all.xml"


def pins():
    files = {
        **train.bind(PANEL),
        **general.materials(),
        **guide.pins(),
        str(guide.SOURCE): GUIDE,
        str(E / "protocol.md"): PLAN,
        str(E / "sampling.md"): SCHEME,
        str(c.E / "training.json"): CALIBRATION,
        **{str(path(k)): v for k, v in TEST.items()},
        **c.pins([R / "roster.py", c.R / "corpus.py"]),
    }
    c.verify(files)
    return files


def rng(tag):
    return np.random.Generator(np.random.PCG64(int(c.digest(f"{SEED}/{tag}")[:16], 16)))


class Population:
    def __init__(self):
        prior = train.training(CALIBRATION) + c.roster(PANEL)
        self.words = {
            c.identity(r[k]) for r in prior for k in ("page", "answer") if r.get(k)
        }
        self.words.update(
            c.identity(r["question"])
            for r in prior
            if r["task"] not in ("wmt22", "translate")
        )
        for i, text, aliases, _ in general.problems():
            self.words.update(map(c.identity, [text, *aliases]))
        heads, families, _ = guide.exclusions()
        for row in guide.inputs(GUIDE):
            heads.add(c.identity(row["title"]))
            families.add(row["family"])
            self.words.update(c.identity(q["text"]) for q in row["questions"])
        self.heads = heads | {r["head"] for r in prior if r.get("head")}
        self.figures = {r["photo"] for r in prior if r.get("photo")}
        self.families = families | {r["family"] for r in prior if r.get("family")}
        self.cuts = Counter()
        self.test = []
        self.fit = []
        self.used = set()
        self.requests = set()
        self.counts = Counter()

    def block(self, group):
        for x in group:
            if x.get("head") in self.heads or x.get("family") in self.families:
                return "related entry"
            if x.get("photo") in self.figures:
                return "prior image"
            for name in ("page", "question", "answer"):
                s = x.get(name)
                if s is None:
                    continue
                if not train.suitable(s):
                    return "unavailable"
                if name != "answer" and not ink.supported(s):
                    return "unprintable"
                if (
                    (name == "answer" and len(s.encode()) > 480)
                    or (name == "page" and len(s) > 1150)
                    or (name == "question" and len(s) > 780)
                ):
                    return "too long"
                h = c.identity(s)
                # Reuse of an ordinary class label such as A does not repeat a request.
                if name == "answer" and x["task"] != "translate":
                    continue
                if name == "question" and x["task"] == "translate":
                    continue
                if h in self.words:
                    return "prior or held item"
                if name == "page" and h in self.used:
                    return "prior page"
                if name == "question" and h in self.requests:
                    return "prior question"
        return None

    def add(self, group, tag):
        reason = self.block(group)
        if reason:
            self.cuts["cal/" + tag + "/" + reason] += 1
            return False
        k = self.counts[tag]
        for slot, r in enumerate(group):
            if r.get("photo"):
                self.figures.add(r["photo"])
            if r.get("family"):
                self.families.add(r["family"])
            if r.get("page"):
                self.used.add(c.identity(r["page"]))
            if r["task"] != "translate":
                self.requests.add(c.identity(r["question"]))
            i = c.digest(f"gain/{tag}/{k}/{slot}")
            family = r.get("family", c.digest(f"calibration/{tag}/{k}"))
            if r["task"] == "dialogue":
                pictured = k % 2 == 0
            elif r["task"] in ("translate", "reading"):
                pictured = k % 4 != 0
            else:
                pictured = True
            self.fit.append(
                {
                    **r,
                    "id": i,
                    "slot": slot,
                    "family": family,
                    "picture": pictured,
                    "serif": bool(int(i[6:8], 16) % 2),
                    "damage": 1 + int(i[:4], 16) % 31 if k % 3 else 0,
                }
            )
        self.counts[tag] += 1
        return True


def wmt(b):
    seen = set()
    rgb = set()
    for src in TEST:
        stats = Counter()
        dst = direction(src)
        root = XML.parse(path(src)).getroot()
        assert root.get("id") == "wmttest2023"
        (data,) = root.findall("collection[@id='general']")
        for doc in data:
            if doc.tag != "doc" or doc.get("origlang") != src:
                raise ValueError("Unrecognized document")
            ref = doc.findall("ref[@translator='refA']")
            if not ref:
                stats["no refA documents"] += 1
                continue
            (labels,) = ref
            (inputs,) = doc.findall("src")
            assert inputs.get("lang") == src and labels.get("lang") == dst
            family = c.digest(f"wmt23/{src}/{doc.get('id')}")
            stats["available documents"] += 1
            left = list(inputs.iter("seg"))
            right = list(labels.iter("seg"))
            if [x.get("id") for x in left] != [x.get("id") for x in right]:
                stats["nonparallel"] += len(left)
                continue
            for x, y in zip(left, right, strict=True):
                stats["segments"] += 1
                q = (x.text or "").strip()
                t = (y.text or "").strip()
                unit = x.get("id")
                if (
                    len(x)
                    or len(y)
                    or not t
                    or not 8 <= len(q) <= 200
                    or not re.search(r"[A-Za-z]" if src == "en" else r"[一-鿿]", q)
                ):
                    stats["script, structure, availability or length"] += 1
                    continue
                if not train.suitable(q) or not ink.supported(q):
                    stats["unprintable"] += 1
                    continue
                h = c.identity(q)
                if h in seen:
                    stats["duplicate source"] += 1
                    continue
                if h in b.words or c.identity(t) in b.words:
                    stats["earlier normalized field"] += 1
                    continue
                try:
                    im = ink.visual_hash(ink.snapshot(q))
                except ValueError:
                    stats["unprintable"] += 1
                    continue
                if im in rgb:
                    stats["duplicate pixels"] += 1
                    continue
                i = c.digest(f"gain/23/{src}/{family}/{unit}")
                b.test.append(
                    dict(
                        task="wmt23",
                        source="wmt23",
                        id=i,
                        family=family,
                        page=q,
                        question=c.TRANSLATE[dst],
                        direction=dst,
                        picture=True,
                        serif=True,
                        damage=1 + int(i[:4], 16) % 31,
                        answer=t,
                        domain=doc.get("domain"),
                        page_rgb=im,
                        ordinal=unit,
                    )
                )
                seen.add(h)
                rgb.add(im)
                stats["eligible"] += 1
        print("translation", src, stats, flush=True)
        b.cuts.update({src + "/" + k: v for k, v in stats.items()})
    b.words.update(c.identity(x[k]) for x in b.test for k in ("page", "answer"))


def bilingual(b):
    files = c.source("chat/parallel.json")["files"]
    root = c.HOME / "chat/parallel"
    for tag, n in TAGS.items():

        def opened(key, dtype):
            name = f"{tag}/fit.{key}"
            return np.memmap(c.check(root / name, files[name]), mode="r", dtype=dtype)

        table = opened("idx", train.TABLE)
        tokens = opened("u16", "<u2")
        for idx in rng(tag).permutation(len(table) // 2):
            j = int(idx)
            pair = train.translated(tag, table, tokens, j)
            if not (
                8 <= len(pair["en"]) <= 320
                and 3 <= len(pair["zh"]) <= 165
                and train.lang(pair["en"]) == "en"
                and train.lang(pair["zh"]) == "zh"
            ):
                b.cuts[tag + "/language or length"] += 1
                continue
            b.add(
                [
                    dict(
                        task="translate",
                        source=tag,
                        ordinal=j,
                        direction=d,
                        page=pair[direction(d)],
                        question=c.TRANSLATE[d],
                        answer=pair[d],
                    )
                    for d in ("en", "zh")
                ],
                tag,
            )
            if b.counts[tag] >= n:
                break
        print(tag, b.counts[tag], flush=True)


def reading(b):
    loc = c.HOME / "reading-transfer/cohort"
    cuts = c.source("reading-transfer/population.json")["private"]
    pairs = np.load(c.check(loc / "pairs.npy", cuts["pairs.npy"]), allow_pickle=False)
    need = set(map(int, pairs.flat))
    data = {
        j: r
        for j, r in enumerate(c.consume(loc / "rows.jsonl.gz", cuts["rows.jsonl.gz"]))
        if j in need
    }
    for pos in rng("passages").permutation(len(pairs)):
        first, second = map(int, pairs[pos])
        row = data[first]
        lang = "zh" if row["corpus"] in ("DRCD", "CMRC", "DuReader") else "en"
        tag = "passages/" + lang
        if b.counts[tag] >= 128:
            continue
        group = []
        for j in (first, second):
            x = data[j]
            text = x["passage"]
            assert text == row["passage"] and x["document"] == row["document"]
            start, width = divmod(x["sites"][0], 96)
            assert 0 <= start < start + width + 1 <= len(text)
            group.append(
                dict(
                    task="reading",
                    source=x["corpus"],
                    family=x["document"],
                    ordinal=j,
                    page=text,
                    question=c.COPY[lang] + x["question"],
                    answer=text[start : start + width + 1],
                )
            )
        b.add(group, tag)
        if b.counts["passages/en"] + b.counts["passages/zh"] == 256:
            break
    print("reading", b.counts, flush=True)


def dictionaries(b):
    e = train.entry
    v = train.vocabulary()
    src = c.check(c.HOME / "shelf/fit.db", c.source("shelf/fit.json")["index"])
    with train.reader("fit", pictures=False) as book, sqlite3.connect(
        src.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    ) as db:
        keys = [n for (n,) in db.execute("select name from pages order by name")]
        for index in rng("books").permutation(len(keys)):
            n = int(index)
            page = book.lookup(keys[n])
            if (
                not train.suitable(page.head)
                or page.group in b.families
                or c.identity(page.head) in b.heads
            ):
                continue
            types = {s["source"] for s in page.sections}
            for tag in e.CHOICES:
                if b.counts[tag] >= 16 or not any(
                    s in types for s, f in e.KEYS[tag][0]
                ):
                    continue
                fields = e.pair(page, tag, v)
                if not fields:
                    continue
                pair = [
                    dict(
                        task="book",
                        source=tag,
                        ordinal=n,
                        head=c.identity(page.head),
                        family=page.group,
                        page=page.text(),
                        question=e.ask(
                            page.head,
                            q["source"],
                            q["field"],
                            bool((b.counts[tag] + j) % 2),
                        ),
                        answer=q["reference"],
                    )
                    for j, q in enumerate(fields)
                ]
                if b.add(pair, tag):
                    break
            if all(b.counts[k] >= 16 for k in e.CHOICES):
                break
    print("books", b.counts, flush=True)


def extra(b):
    data = c.read(
        c.ML / "long-vision-v1/data.json", c.RELATED["long-vision-v1/data.json"]
    )
    src = c.check(c.ML / "long-vision-v1/sources.sqlite3", data["database"])
    with sqlite3.connect(
        src.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    ) as db:
        for task in ("charts", "science", "dialogue"):
            for ix in rng(task).permutation(data["counts"][task]):
                j = int(ix)
                x = orjson.loads(
                    db.execute(
                        "select payload from samples where domain=? and idx=?",
                        (task, j),
                    ).fetchone()[0]
                )
                label = task
                y = dict(
                    task=task,
                    source=task,
                    ordinal=j,
                    answer=x["answer"],
                    question=x["prompt"],
                )
                if task == "dialogue":
                    label += "/" + train.lang(x["prompt"])
                    if (
                        len(y["answer"]) > 220
                        or len(y["question"]) > 420
                        or b.counts[label] >= 192
                    ):
                        continue
                else:
                    p = Path(x["path"]) if "path" in x else c.ML / "images" / x["image"]
                    assert not p.is_absolute() and p.is_relative_to(c.ML)
                    y.update(file=str(p), photo=c.sha(p))
                b.add([y], label)
                if (
                    b.counts[label] >= 192
                    if task != "dialogue"
                    else b.counts["dialogue/en"] + b.counts["dialogue/zh"] >= 384
                ):
                    break


def store(dest, key, seq):
    safe = []
    targets = []
    for j, item in enumerate(seq):
        row = item.copy()
        targets.append(dict(id=row["id"], answer=row.pop("answer")))
        safe.append(dict(**row, limit=LIMIT[row["task"]], index=j))
    assert len(seq) == len({r["id"] for r in safe})
    return dict(
        n=len(seq),
        inputs=c.rows(dest / (key + ".jsonl.gz"), safe),
        labels=c.rows(dest / (key + ".answers.jsonl.gz"), targets),
        tasks=Counter(x["task"] for x in seq),
        pictured=Counter(x["task"] for x in seq if x["picture"]),
        order=c.digest(orjson.dumps([x["id"] for x in safe])),
    )


def build(plan):
    start = c.start()
    if plan != PLAN or (E / "cohort.json").exists() or DATA.exists():
        raise ValueError("Bad protocol or existing cohort")
    files = pins()
    b = Population()
    wmt(b)
    bilingual(b)
    reading(b)
    dictionaries(b)
    extra(b)
    groups = {
        direction(x): len(
            {r["family"] for r in b.test if r["direction"] == direction(x)}
        )
        for x in TEST
    }
    quotas = {
        **TAGS,
        **{k: 16 for k in train.entry.CHOICES},
        "passages/en": 128,
        "passages/zh": 128,
        "charts": 192,
        "science": 192,
        "dialogue/en": 192,
        "dialogue/zh": 192,
    }
    print("calibration", b.counts, "WMT23", groups, flush=True)
    if (
        not all(b.counts[t] >= 0.8 * n for t, n in quotas.items())
        or min(groups.values()) < 100
    ):
        raise ValueError("Inadequate coverage")
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        fit = store(folder, "cal", b.fit)
        test = store(folder, "wmt23", b.test)
        c.verify(files)
        folder.rename(DATA)
    body = dict(
        bindings=files,
        cal=fit,
        wmt23=test,
        documents_by_target=groups,
        wmt23_by_target=Counter(x["direction"] for x in b.test),
        domains=Counter(x["direction"] + "/" + x["domain"] for x in b.test),
        counts=b.counts,
        excluded=b.cuts,
        cost=c.cost(start),
    )
    print("sealed", c.save(E / "cohort.json", body), body["cost"], flush=True)


def inputs(part, pin):
    if part not in ("cal", "wmt23"):
        raise ValueError("Unknown input collection")
    body = c.read(E / "cohort.json", pin)
    assert body["bindings"] == pins()
    info = body[part]
    rows = list(c.consume(DATA / (part + ".jsonl.gz"), info["inputs"]))
    assert info["n"] == len(rows) and info["order"] == c.digest(
        orjson.dumps([x["id"] for x in rows])
    )
    assert all("answer" not in x for x in rows)
    return rows


if __name__ == "__main__":
    build(*sys.argv[1:])
