"""Public-data selection. Images are made later from a ledger without answer addresses."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import os
import sys
import orjson

from radial.ilm.tokens import partner_bytes, QWEN
from research.vision_paths import raw_root
from . import paper
from .study import LANGS, c, W, R, E, rank, norm, start, bindings, publish, receipt

FILES = {
    "train-v1.1.json": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "cmrc2018_train.json": "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
    "MLQA_V1.zip": "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8",
}


def files():
    if "EQUISYMBOL_PASSAGES" in os.environ:
        root = Path(os.environ["EQUISYMBOL_PASSAGES"])
        paths = [root / name for name in FILES]
    else:
        root = raw_root()
        paths = [
            Path(".local/squad/train-v1.1.json"),
            root / "cmrc2018/cmrc2018_train.json",
            root / "mlqa/MLQA_V1.zip",
        ]
    return tuple(c.check(p, FILES[p.name]) for p in paths)


def atlas():
    return {name: c.sha(paper.ROOT / name) for name, _, _ in paper.FACES}


class Registry:
    def __init__(self, idx=None):
        idx = idx or {}
        self.ids = set(idx.get("ids", []))
        self.questions = set(idx.get("questions", []))
        self.pages = set(idx.get("pages", []))

    def remember(self, doc):
        self.pages.add(c.digest(norm(doc["page"])))
        for row in doc["questions"]:
            self.ids.add(c.digest(row["id"]))
            self.questions.add(c.digest(norm(row["ask"])))

    def fingerprint(self):
        return {k: len(v) for k, v in vars(self).items()}


def address(p, q):
    """Use exact character addresses only. No search or approximate rescue."""
    sites = []
    for target in q["answers"]:
        start = target["answer_start"]
        if not isinstance(start, int) or start < 0:
            continue
        t = target["text"]
        if p[start : start + len(t)] != t or not norm(t):
            continue
        pos = (start, start + len(t))
        if pos not in sites:
            sites.append(pos)
    return sites


def candidates(par, faces, alphabet, bans, stats):
    txt = par["context"]
    for item in sorted(par["qas"], key=lambda x: rank("q", x["id"])):
        q = item["question"]
        ident = item["id"]
        if (
            not q
            or len(q) > 256
            or not norm(q)
            or "<|" in q
            or not paper.supports(q, faces)
        ):
            stats["question_shape"] += 1
            continue
        if c.digest(ident) in bans.ids or c.digest(norm(q)) in bans.questions:
            stats["excluded_question"] += 1
            continue
        sites = address(txt, item)
        if not sites:
            stats["no_literal_address"] += 1
            continue
        a, b = sites[0]
        if b - a > 96 or len(alphabet.encode(txt[a:b])) > 24:
            stats["long_answer"] += 1
            continue
        yield dict(id=ident, ask=q, sites=sites)


def pair(p, rows):
    for left, right in combinations(rows, 2):
        if left["id"] == right["id"] or norm(left["ask"]) == norm(right["ask"]):
            continue
        a, b = left["sites"][0]
        i, j = right["sites"][0]
        if not (b <= i or j <= a):
            continue
        s, t = norm(p[a:b]), norm(p[i:j])
        if s not in t and t not in s:
            return [left, right]
    return None


def select(docs, lang, train, alphabet, bans, limit):
    rows = []
    titles = set()
    pool = []
    stats = Counter()
    for doc in docs:
        title = c.digest(norm(doc["title"]))
        for par in doc["paragraphs"]:
            if len(par["qas"]) >= 2:
                pool.append((rank("page", par["context"]), title, par))
    stats["paragraphs_with_two"] = len(pool)
    low, high = (45, 680) if lang == "zh" else (60, 1200)
    for key, title, par in sorted(pool, key=lambda x: x[:2]):
        if len(rows) >= limit:
            break
        stats["examined"] += 1
        if not train and title in titles:
            stats["article_repeat"] += 1
            continue
        passage = par["context"]
        if not low <= len(passage) <= high or "<|" in passage or not norm(passage):
            stats["bounds"] += 1
            continue
        if c.digest(norm(passage)) in bans.pages:
            stats["excluded_paragraph"] += 1
            continue
        faces = paper.style(lang, train, key)[0]
        if not paper.supports(passage, faces):
            stats["letter_coverage"] += 1
            continue
        qs = pair(passage, candidates(par, faces, alphabet, bans, stats))
        if qs is None:
            stats["no_disjoint_pair"] += 1
            continue
        doc = dict(lang=lang, key=key, title=title, page=passage, questions=qs)
        bans.remember(doc)
        titles.add(title)
        rows.append(doc)
    stats.update(dict(accepted=len(rows), titles=len(titles)))
    return rows, dict(stats)


def mlqa(z, lang):
    return orjson.loads(
        z.read(f"MLQA_V1/test/test-context-{lang}-question-{lang}.json")
    )["data"]


def partition(held):
    # Split off labels before making any images. Only original questions and
    # the fixed rotation of unmarked pages are offered to the blind producer.
    cases = []
    gold = []
    for lang, docs in held.items():
        if len(docs) == 1:
            raise RuntimeError("No exchange possible")
        for j, d in enumerate(docs):
            cases.append(
                dict(
                    d,
                    questions=[dict(id=q["id"], ask=q["ask"]) for q in d["questions"]],
                    donor=docs[(j + 1) % len(docs)]["key"],
                )
            )
            gold.append(dict(key=d["key"], sites=[q["sites"] for q in d["questions"]]))
    return cases, gold


def describe(doc):
    return {k: doc[k] for k in ("key", "title", "lang")} | dict(
        page=c.digest(doc["page"]),
        ids=[q["id"] for q in doc["questions"]],
        requests=[c.digest(q["ask"]) for q in doc["questions"]],
    )


def main(history):
    tick = start("sources")
    exclusions = receipt("history", history)
    pinned = bindings(
        R / "sources.py",
        R / "paper.py",
        "radial/ilm/tokens.py",
        "radial/stream_actions.py",
    )
    book = partner_bytes()
    english, chinese, zipfile = files()
    held, exam = {}, {}
    bans = Registry(exclusions)
    avoid = Registry()
    with ZipFile(zipfile) as z:
        for lang in LANGS:
            articles = mlqa(z, lang)
            for doc in articles:
                for par in doc["paragraphs"]:
                    avoid.pages.add(c.digest(norm(par["context"])))
                    for q in par["qas"]:
                        avoid.questions.add(c.digest(norm(q["question"])))
            held[lang], exam[lang] = select(
                articles, lang, False, book, bans, 128 if lang in LANGS[:2] else 64
            )
            print("held", lang, exam[lang], flush=True)
    blocked = avoid.fingerprint()
    train, school = {}, {}
    for lang, path in (("en", english), ("zh", chinese)):
        docs = c.read(path)["data"]
        train[lang], school[lang] = select(docs, lang, True, book, avoid, 2048)
        print("training", lang, school[lang], flush=True)
    count = min(map(len, train.values())) // 8 * 8
    if count < 1024 or any(len(held[k]) < 64 for k in LANGS[:2]):
        raise ValueError("The bilingual releases do not qualify")
    roster = sorted(
        [r for rows in train.values() for r in rows[:count]], key=lambda r: r["key"]
    )
    panel, gold = partition(held)
    pool = roster + panel
    if len({norm(r["page"]) for r in pool}) != len(pool) or len(
        {norm(q["ask"]) for r in pool for q in r["questions"]}
    ) != 2 * len(pool):
        raise ArithmeticError("Unexpected duplicate")
    paths = {"training": roster, "panel": panel, "references": gold}
    private = {
        name: c.rows(W / (name + ".jsonl.gz"), data) for name, data in paths.items()
    }
    publish(
        "sources",
        dict(
            bindings=pinned,
            history=history,
            originals=FILES,
            tokenizer=QWEN,
            fonts=atlas(),
            reservation=blocked,
            training=school,
            held=exam,
            private=private,
            pairs_per_language=count,
            exams=[describe(r) | {"donor": r["donor"]} for r in panel],
            training_index=c.rows(
                E / "training-index.jsonl.gz", (describe(r) for r in roster)
            ),
        ),
        tick,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
