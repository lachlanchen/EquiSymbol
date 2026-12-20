"""Sample intact training pairs from the addressed corpora, without test answers."""

from collections import Counter, defaultdict
import re
import sqlite3
import sys

import numpy as np
import orjson

from equisymbol.visual_dialogue import ink
from radial.ilm.tokens import vocabulary
from radial.stream_dialogue import END, ID_MASK, SUPERVISE
from research import stream_entry_pairs as entry
from research.stream_shelf import reader
from research.stream_turns import TABLE, key, norm
from . import common as c

PATH = c.W / "training.jsonl.gz"
OUT = c.E / "training.json"
PARALLEL = {"news": 4096, "ted": 2048, "opus": 2048}
READING = {
    "SQuAD": 768,
    "NewsQA": 384,
    "NaturalQuestionsShort": 384,
    "HotpotQA": 256,
    "AdversarialQA": 256,
    "CMRC": 1024,
    "DRCD": 1010,
    "DuReader": 14,
}
BOOKS = 192
EXTRA = {"formation": 512, "charts": 768, "science": 512, "dialogue": 768}
FILES = (
    c.R / "corpus.py",
    "research/stream_shelf.py",
    "research/stream_entry_pairs.py",
    "research/stream_turns.py",
    "radial/stream_dialogue.py",
    "radial/stream_codec.py",
    "models/glyph-stream/bytes.json",
)
SEED = c.SEED + 701


def bind(panel):
    files = c.common() | c.pins(FILES)
    files[str(c.E / "panel.json")] = panel
    for path in (
        "chat/parallel.json",
        "reading-transfer/population.json",
        "shelf/fit.json",
    ):
        files[str(c.BASE / path)] = c.PINS[path]
    files[str(c.ML / "long-vision-v1/data.json")] = c.RELATED[
        "long-vision-v1/data.json"
    ]
    c.verify(files)
    return files


def rng(tag):
    return np.random.Generator(np.random.PCG64(int(c.digest(f"{SEED}/{tag}")[:16], 16)))


def lang(s):
    return "zh" if re.search(r"[一-鿿]", s) else "en"


def suitable(s):
    # No hidden tokenizer controls may be read into a role.
    return bool(s.strip()) and "<|" not in s and "\ufffd" not in s and "\x00" not in s


class Roster:
    def __init__(self, panel):
        blocked = c.roster(panel)
        self.pictures = {r["photo"] for r in blocked if "photo" in r}
        self.heads = {r["head"] for r in blocked if "head" in r}
        self.evidence = {c.identity(r["page"]) for r in blocked if "page" in r}
        self.questions = {
            c.identity(r["question"]) for r in blocked if r["task"] != "wmt22"
        }
        self.families = {r["family"] for r in blocked}
        self.held = self.evidence | self.questions
        self.inputs = set()
        self.accepted = []
        self.tally = Counter()
        self.cuts = Counter()
        self.names = Counter()
        self.illustrated = Counter()

    def admit(self, pair, label):
        failure = self.reason(pair)
        if failure:
            self.cuts[label + "/" + failure] += 1
            return False
        for r in pair:
            self.inputs.add(self.input_id(r))
        self.accepted.append(pair)
        self.tally[label] += 1
        return True

    @staticmethod
    def input_id(r):
        return c.digest(
            (r.get("photo") or c.identity(r["page"])) + "/" + c.identity(r["question"])
        )

    def reason(self, pair):
        assert len(pair) == 2
        if c.identity(pair[0]["answer"]) == c.identity(pair[1]["answer"]):
            return "answers coincide"
        if self.input_id(pair[0]) == self.input_id(pair[1]):
            return "inputs coincide"
        for r in pair:
            q, y, p = r["question"], r["answer"], r.get("page")
            if self.input_id(r) in self.inputs:
                return "repeated"
            if (
                r.get("photo") in self.pictures
                or r.get("family") in self.families
                or r.get("head") in self.heads
            ):
                return "source held"
            if (
                not suitable(q)
                or not suitable(y)
                or (p is not None and not suitable(p))
            ):
                return "malformed"
            if (
                c.identity(q) in self.held
                or c.identity(y) in self.held
                or (p is not None and c.identity(p) in self.held)
            ):
                return "surface held"
            if len(q) > 780 or len(y.encode()) > 480 or (p and len(p) > 1150):
                return "length"
            if not ink.supported(q) or (p and not ink.supported(p)):
                return "print"
        return None


def translated(tag, table, data, j):
    pieces = []
    vocab = vocabulary()
    for r in table[2 * j : 2 * j + 2]:
        k = int(r["offset"]) + int(r["n"])
        tokens = data[k - int(r["loss"]) : k]
        assert (tokens & SUPERVISE).all() and tokens[-1] == (SUPERVISE | END)
        assert key((tokens & ID_MASK).tobytes()) == r["response"].tobytes()
        pieces.append(vocab.decode((tokens[:-1] & ID_MASK).tolist()))
    en, zh = pieces
    assert (
        key(key(norm(en)) + key(norm(zh)))
        == table[2 * j]["family"].tobytes()
        == table[2 * j + 1]["family"].tobytes()
    )
    return {"en": en, "zh": zh}


def parallel(b):
    files = c.source("chat/parallel.json")["files"]
    root = c.HOME / "chat/parallel"
    for tag, n in PARALLEL.items():

        def data(ext, dtype):
            name = f"{tag}/fit.{ext}"
            return np.memmap(c.check(root / name, files[name]), mode="r", dtype=dtype)

        table = data("idx", TABLE)
        tokens = data("u16", "<u2")
        assert not len(table) % 2
        pool = []
        for ix in rng(tag).permutation(len(table) // 2):
            j = int(ix)
            x = translated(tag, table, tokens, j)
            if not (
                8 <= len(x["en"]) <= 320
                and 3 <= len(x["zh"]) <= 165
                and lang(x["zh"]) == "zh"
                and lang(x["en"]) == "en"
            ):
                b.cuts[tag + "/script or length"] += 1
                continue
            pool.append((j, x))
            if len(pool) == 2:
                dst = ("en", "zh")[b.tally[tag] % 2]
                src = "zh" if dst == "en" else "en"
                pair = [
                    dict(
                        task="translate",
                        source=tag,
                        ordinal=i,
                        page=r[src],
                        question=c.TRANSLATE[dst],
                        direction=dst,
                        answer=r[dst],
                    )
                    for i, r in pool
                ]
                b.admit(pair, tag)
                pool = []
                if b.tally[tag] == n:
                    break
        assert b.tally[tag] == n
        print("parallel", tag, n, flush=True)


def passages(b):
    path = c.HOME / "reading-transfer/cohort"
    store = c.source("reading-transfer/population.json")["private"]
    pairs = np.load(c.check(path / "pairs.npy", store["pairs.npy"]), allow_pickle=False)
    needed = set(map(int, pairs.flat))
    by = {
        i: r
        for i, r in enumerate(c.consume(path / "rows.jsonl.gz", store["rows.jsonl.gz"]))
        if i in needed
    }
    assert len(by) == len(needed) == 2 * len(pairs)
    pages = set()
    for j in rng("passage").permutation(len(pairs)):
        left, right = map(int, pairs[j])
        doc = by[left]
        tag = doc["corpus"]
        if b.tally[tag] >= READING[tag]:
            continue
        p = doc["passage"]
        if doc["document"] in pages or by[right]["corpus"] != tag:
            continue
        label = "zh" if tag in ("CMRC", "DRCD", "DuReader") else "en"
        pair = []
        for i in (left, right):
            r = by[i]
            assert r["passage"] == p
            start, width = divmod(r["sites"][0], 96)
            assert 0 <= start < start + width + 1 <= len(p)
            pair.append(
                dict(
                    task="reading",
                    source=tag,
                    ordinal=i,
                    page=p,
                    question=c.COPY[label] + r["question"],
                    answer=p[start : start + width + 1],
                    family=r["document"],
                    answer_start=start,
                )
            )
        if b.admit(pair, tag):
            pages.add(doc["document"])
    assert sum(b.tally[k] for k in READING) >= 4000
    print("passages", {k: b.tally[k] for k in READING}, flush=True)


def heads(b):
    # Use the old field mappings. Order rows by a fresh permutation of training
    # keys. No query-specific clipping, reordering or highlighting within a page.
    with reader("fit", pictures=False) as db:
        path = c.HOME / "shelf/fit.db"
        c.check(path, c.source("shelf/fit.json")["index"])
        with sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        ) as con:
            keys = [n for (n,) in con.execute("select name from pages order by name")]
        seen = set()
        v = vocabulary()
        for idx in rng("books").permutation(len(keys)):
            n = int(idx)
            p = db.lookup(keys[n])
            if (
                p.group in seen
                or p.group in b.families
                or c.identity(p.head) in b.heads
            ):
                continue
            if not suitable(p.head):
                continue
            types = {s["source"] for s in p.sections}
            for tag in entry.CHOICES:
                if b.tally[tag] >= BOOKS or not any(
                    s in types for s, f in entry.KEYS[tag][0]
                ):
                    continue
                fields = entry.pair(p, tag, v)
                if not fields:
                    continue
                pair = []
                for i, r in enumerate(fields):
                    zh = bool((b.tally[tag] + i) % 2)
                    q = entry.ask(p.head, r["source"], r["field"], zh)
                    pair.append(
                        dict(
                            task="book",
                            source=tag,
                            ordinal=n,
                            section=r["section"],
                            field=r["field"],
                            named=r["source"],
                            head=c.identity(p.head),
                            family=p.group,
                            question=q,
                            page=p.text(),
                            answer=r["reference"],
                        )
                    )
                if b.admit(pair, tag):
                    b.names.update(set(s["source"] for s in p.sections))
                    seen.add(p.group)
                    break
            if all(b.tally[k] >= BOOKS for k in entry.CHOICES):
                break
        print("headwords", {k: b.tally[k] for k in entry.CHOICES}, flush=True)
        assert len(seen) == BOOKS * len(entry.CHOICES)


def free_examples(b):
    root = c.ML / "long-vision-v1"
    data = c.read(root / "data.json", c.RELATED["long-vision-v1/data.json"])
    db = c.check(root / "sources.sqlite3", data["database"])
    seen = set()
    with sqlite3.connect(
        db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    ) as con:
        for tag, n in EXTRA.items():
            pool = defaultdict(list)
            for ix in rng(tag).permutation(data["counts"][tag]):
                j = int(ix)
                x = orjson.loads(
                    con.execute(
                        "select payload from samples where domain=? and idx=?", (tag, j)
                    ).fetchone()[0]
                )
                label = lang(x["prompt"])
                r = dict(
                    task=tag,
                    source=tag,
                    ordinal=j,
                    question=x["prompt"],
                    answer=x["answer"],
                )
                if tag == "dialogue":
                    if (
                        len(r["answer"]) > 220
                        or len(r["question"]) > 420
                        or b.tally[tag + "/" + label] >= n // 2
                    ):
                        continue
                    # Text-only instructions are shown entirely as pixels.
                    r["page"] = r["question"]
                else:
                    loc = (
                        c.Path(x["path"])
                        if "path" in x
                        else c.ML / "images" / x["image"]
                    )
                    assert not loc.is_absolute() and loc.is_relative_to(c.ML)
                    r.update(file=str(loc), photo=c.sha(loc))
                    if r["photo"] in seen:
                        continue
                    if tag == "formation":
                        r.update(named=x["source"], head=c.identity(x["head"]))
                        if r["head"] in b.heads:
                            continue
                lane = label if tag == "dialogue" else tag
                queue = pool[lane]
                queue.append(r)
                if len(queue) == 2:
                    pair = queue[:]
                    queue.clear()
                    if tag != "dialogue" and pair[0]["photo"] == pair[1]["photo"]:
                        continue
                    if b.admit(pair, tag):
                        if tag == "dialogue":
                            b.tally[tag + "/" + label] += 1
                        else:
                            b.illustrated.update(row.get("named", tag) for row in pair)
                            seen.update(row["photo"] for row in pair)
                if b.tally[tag] == n:
                    break
            print("mixed", tag, b.tally[tag], flush=True)
            assert b.tally[tag] == n


def order(b):
    data = b.accepted
    rt = rng("style")
    for ident, j in enumerate(rng("batch").permutation(len(data))):
        pair = data[j]
        assert pair[0]["task"] == pair[1]["task"]
        style = int(rt.integers(0, 4))
        for slot, r in enumerate(pair):
            r.update(
                pair=ident,
                slot=slot,
                picture=(r["task"] == "dialogue" or "photo" in r or style != 0),
                serif=bool(rt.integers(2)),
                damage=int(rt.integers(1, 32)) if rt.random() < 0.35 else 0,
            )
            if r["task"] == "dialogue":
                del r["page"]
            yield r


def main(panel):
    t = c.start()
    assert not PATH.exists() and not OUT.exists()
    b = Roster(panel)
    binding = bind(panel)
    parallel(b)
    passages(b)
    heads(b)
    free_examples(b)
    train = list(order(b))
    assert len(train) == 2 * len(b.accepted)
    ledger = dict(
        bindings=binding,
        panel=panel,
        examples=len(train),
        pairs=len(train) // 2,
        sources=b.tally,
        excluded=b.cuts,
        appearing_in_entries=b.names,
        pictures=b.illustrated,
        tasks=Counter(r["task"] for r in train),
        question_as_image=Counter(r["task"] for r in train if r["picture"]),
        training=c.rows(PATH, train),
        cost=c.cost(t),
    )
    print(
        c.save(OUT, ledger),
        ledger["examples"],
        ledger["tasks"],
        ledger["cost"],
        flush=True,
    )


def training(pin):
    ledger = c.closed("training.json", pin)
    data = list(c.consume(PATH, ledger["training"]))
    assert ledger["examples"] == len(data) == ledger["pairs"] * 2
    assert all((r["pair"], r["slot"]) == divmod(i, 2) for i, r in enumerate(data))
    return data


if __name__ == "__main__":
    main(*sys.argv[1:])
