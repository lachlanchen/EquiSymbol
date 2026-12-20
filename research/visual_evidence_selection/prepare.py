"""One training projection. No evaluation pages, value text targets or language model."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from equisymbol.visual_dialogue import glance, volume, ink
from research.visual_dialogue import common as c
from research.visual_library import choose as legacy, phrasing

R = Path("research/visual_evidence_selection")
W = c.HOME / "visual-evidence-selection"
E = c.BASE / "visual-evidence-selection"
TRAIN = "44df9284c022d0b7103e01f211edeea7158814e2a422bff3f53cbc02fdb2e693"
SPEC = "22e2d48b8d24603ba4809a7a1cb7a40c28d2ee5dd44242381b5dc2288080ce6a"
SEED = 1200385
INPUT = W / "batches.npz"
TRACE = W / "requests.jsonl.gz"
PRE = E / "training.json"
N = 8

VOICE = (
    (
        "In the entry for {w}, what does the {f} field say?",
        "查{w}的时候，{f}这一栏是怎么写的？",
    ),
    (
        "Quote the {f} for {w}. I need the precise wording.",
        "我要{w}的{f}，请引用词典原话。",
    ),
    (
        "Please find {w} and tell me its {f} in the words of this book.",
        "请告诉我{w}的{f}。照书上那样写。",
    ),
    ("Just the {f} of {w} please.", "帮我找一下“{w}”的{f}。"),
    (
        "To check my notes on {w}, I need the {f}. Please be exact.",
        "关于“{w}”，我只想知道{f}。",
    ),
    ("Write down the exact {f} listed under {w}.", "把“{w}”的{f}抄下来吧。"),
    (
        "From the dictionary, could you get me the {f} of {w}?",
        "这本书里{w}的{f}是什么？只要原文。",
    ),
    (
        "What does {w} have for its {f}? Give just the relevant part.",
        "给我看看{w}词条的{f}，只回答这一项。",
    ),
    (
        "I am interested in {w}. Give me the {f} from the printed record.",
        "查一查{w}这个词，我需要知道它的{f}。",
    ),
    ("{w}: {f}?", "“{w}”的{f}？"),
    (
        "Can you copy out the {f} section under {w}, including any punctuation?",
        "我在做笔记。请给出“{w}”的{f}，标点照录。",
    ),
    (
        "For {w} I would like its {f}. Include nothing else.",
        "查“{w}”的{f}，请只给出对应内容。",
    ),
)
MULTI = (
    ("Show how {w} was written through history.", "给我瞧瞧{w}历代的写法。"),
    (
        "Count the historical forms of {w} on this sheet.",
        "数一下这张图上{w}有几种古代字形。",
    ),
    (
        "How many different drawings are there of {w}? Tell me the number.",
        "这页里面关于{w}的字形图共有几张？告诉我数量。",
    ),
    (
        "I want to compare the different forms of {w} over time.",
        "我想对照{w}在不同时期的写法。",
    ),
    (
        "How many old forms does the entry for {w} illustrate?",
        "插图里能看到多少个{w}的古文字字形？",
    ),
    (
        "I'd like to count just the historical pictures of {w}. Answer with a number.",
        "指出{w}的历史字形有多少幅，只给数字。",
    ),
    ("Give me the history of the character {w} in pictures.", "用图展示{w}的演变。"),
    (
        "Count the examples of different scripts in the record of {w}.",
        "请统计资料里{w}有几种字体。",
    ),
)
COMPLETE = (
    ("Let me read everything you have on {w}.", "让我看看{w}词条的全部资料。"),
    ("Tell me about {w}.", "给我讲讲{w}吧。"),
    ("Can I see the full entry for {w}?", "能给我看看{w}的完整词条吗？"),
)


def pinned(method):
    data = c.read(legacy.E / "requests.json", TRAIN)
    base = {
        **data["bindings"],
        str(legacy.E / "requests.json"): TRAIN,
        str(E / "protocol.md"): SPEC,
        str(E / "method.md"): method,
        **c.pins(
            [
                R / "prepare.py",
                c.M / "glance.py",
                c.M / "spot_ink.py",
                c.M / "fovea.py",
                c.M / "ink.py",
            ]
        ),
    }
    c.verify(base)
    return base


def collect():
    heads = {}
    items = []
    with volume.library() as book:
        for i, r in enumerate(legacy.source(TRAIN, "fit")):
            page = book.lookup(r["title"])
            t, _ = volume.table(book, page)
            picture, boxes = t.render()
            if (
                page.group != r["family"]
                or ink.visual_hash(picture) != r["images"]["clear"]
            ):
                raise ValueError("Wrong source entry")
            rules = glance.detect(picture)
            assert (
                len(rules.bands) == len(t.rows)
                and rules.keep(picture, range(len(t.rows))).tobytes()
                == picture.tobytes()
            )
            rowset = set()
            for k, b, row, strip in zip(
                rules.bands, boxes, t.rows, rules.labels(picture), strict=True
            ):
                assert k[0] <= b[1] < b[-1] <= k[1]
                labels = tuple(sorted(set(addr["field"] for addr in row.addresses)))
                rowset.update(labels)
                sig = c.digest(strip.tobytes())
                if sig in heads and heads[sig][1] != labels:
                    raise ValueError("Inconsistent visual supervision")
                heads[sig] = (strip, labels)
            items.append((r["rank"], r["title"], r["pool"], sorted(rowset)))
            if i % 512 == 511:
                print("teaching pages", i + 1, len(heads), flush=True)
    return items, heads


def draws(items, heads, rng):
    vocab = sorted(
        {f for _, labels in heads.values() for f in labels if f in phrasing.NAMES}
    )
    assert set(volume.STAGES) <= set(vocab)
    for i, (rank, title, pool, fields) in enumerate(items):
        listed = [f for f in vocab if f in fields]
        assert listed
        for j in range(N):
            lang = (i + j) % 2
            for _ in range(64):
                if j == 7 and pool == "sign":
                    group = "illustrations"
                    options = MULTI
                elif j == 6 and i % 3 == 0:
                    group = "page"
                    options = COMPLETE
                else:
                    group = rng.choice(listed if j < 3 else vocab).item()
                    options = VOICE
                f = "" if options is not VOICE else phrasing.NAMES[group][lang]
                form = int(rng.integers(len(options)))
                phrase = options[form][lang].format(w=title, f=f)
                serif = bool(rng.integers(2))
                if not ink.supported(phrase, serif):
                    serif = False
                if ink.supported(phrase, serif):
                    break
            else:
                raise ValueError("No suitable question")
            noise = int(rng.integers(1, 32)) if rng.random() < 0.5 else 0
            q = ink.snapshot(phrase, serif=serif, damage=noise)
            sample = glance.sample(q)

            def goal(labels):
                if group == "illustrations":
                    return any(f in volume.STAGES for f in labels)
                return group == "page" or group in labels

            which = [int(goal(tags)) for _, tags in heads.values()]
            assert sum(which) > 0
            item = dict(
                rank=rank,
                position=j,
                language=lang,
                serif=serif,
                damage=noise,
                group=group,
                form=form,
                phrase=phrase,
                seen=int(goal(fields)),
                pixels=c.digest(sample.tobytes()),
                shape=sample.shape,
            )
            yield item, which, sample


def run(method):
    clock = c.start()
    files = pinned(method)
    if any(p.exists() for p in (TRACE, PRE, INPUT)):
        raise FileExistsError(PRE)
    items, heads = collect()
    assert len(items) == 4096
    data = np.empty(len(items) * N * 512 * 192, dtype=np.uint8)
    sizes, rows, goals = [], [], []
    pos = 0
    for r, y, x in draws(items, heads, np.random.default_rng(SEED)):
        data[pos : pos + x.size] = x.ravel()
        pos += x.size
        rows.append(r)
        sizes.append(x.shape)
        goals.append(y)
        if len(rows) % 2048 == 0:
            print("requests", len(rows), pos, flush=True)
    keys = np.stack([x for x, _ in heads.values()])
    xs = np.array(sizes, dtype=np.int32)
    ys = np.array(goals, dtype=np.uint8)
    assert len(xs) == len(ys) == N * len(items)
    c.verify(files)
    arrays = c.install(INPUT, lambda f: np.savez(f, x=data[:pos], wh=xs, y=ys, k=keys))
    trace = c.rows(TRACE, rows)
    result = dict(
        bindings=files,
        method=method,
        train=TRAIN,
        questions=len(rows),
        fields=len(keys),
        pages=len(items),
        input=arrays,
        ledger=trace,
        queries=Counter(x["group"] for x in rows),
        absent=sum(1 - x["seen"] for x in rows),
        shapes=xs.max(0).tolist(),
        pixels=pos,
        cost=c.cost(clock),
    )
    print("teaching", c.save(PRE, result), result["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
