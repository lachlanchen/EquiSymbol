"""Admit training sources with an exclusion test on earlier pages. No test labels."""

from collections import Counter, defaultdict
from functools import lru_cache
from research.ink_span import panels
from research.novel_pages import reserve as old
from research.whole_passage import study as parent
from . import study as w
from .study import c, s, source

FILE = w.W / "train.gz"


def count(a):
    return len("".join(a.split()))


def chunks(s):
    return (s[i : i + 64] for i in range(len(s) - 63))


def records():
    meta = c.read(s.BIPAR / "data.json", s.COURSE)
    raw = c.read(s.TRAIN, meta["bindings"][str(s.TRAIN)])["data"]
    for n, row in enumerate(
        c.consume(parent.LESSONS, meta["files"][parent.LESSONS.name])
    ):
        i, j, k = row["indices"]
        assert n == row["i"] and row["id"] == c.digest(f"passage-28/{i}/{j}/{k}")
        p = raw[i]["paragraphs"][j]
        q = p["qas"][k]
        yield (
            "bipar",
            row["id"],
            [i, j, k],
            p["context"],
            q["question"],
            q["answers"],
            row["alternative"],
            [item["source"] for item in row["examples"]],
        )
    for name, (path, h) in zip(("cmrc", "drcd"), w.EXTRA.items(), strict=True):
        for i, article in enumerate(c.read(path, h)["data"]):
            for j, para in enumerate(article["paragraphs"]):
                for k, qa in enumerate(para["qas"]):
                    yield (
                        name,
                        qa["id"],
                        [i, j, k],
                        para["context"],
                        qa["question"],
                        qa["answers"],
                        None,
                        None,
                    )
    for name in ("d-train", "m-train"):
        for i, (parts, info, _) in enumerate(source.corpus(name)):
            p = " ".join(parts)
            for j, q in enumerate(info):
                label = q["answer"]
                answers = [dict(text=label, answer_start=p.find(label))]
                yield (
                    name,
                    c.digest(f"c3/{name}/{i}/{j}"),
                    [i, j],
                    p,
                    q["question"],
                    answers,
                    None,
                    None,
                )


def choice(p, answers, specified):
    for i, r in enumerate(answers):
        if specified is not None and specified != i:
            continue
        a = r["answer_start"]
        text = r["text"]
        z = a + len(text)
        if 0 <= a < z <= len(p) and 0 < count(text) <= 128 and p[a:z] == text:
            return dict(text=text, left=a, right=z, index=i)
    return None


def rejector(pages):
    ps = {old.normal(x["passage"]) for x in pages}
    qs = {old.normal(q) for x in pages for q in x["queries"]}
    shared = {h for p in ps for h in chunks(p)}

    @lru_cache(maxsize=32768)
    def bad(p):
        x = old.normal(p)
        return x in ps or any(h in shared for h in chunks(x))

    return qs, bad


def admit(stream, gate, qs, bad, stats):
    seen = set()
    for name, key, address, p, q, answers, ix, photo in stream:
        d = stats[name]
        d["supplied"] += 1
        r = choice(p, answers, ix)
        if r is None:
            d["no_address"] += 1
            continue
        if not 0 < count(q) <= 128:
            d["question_length"] += 1
            continue
        if gate.rejects(dict(p=p, key=key, group=name)) or gate.overlaps(q):
            d["guard"] += 1
            continue
        y = old.normal(q)
        if y in qs:
            d["question_shared"] += 1
            continue
        if bad(p):
            d["context_shared"] += 1
            continue
        pair = old.normal(p), y
        if pair in seen:
            d["duplicate"] += 1
            continue
        seen.add(pair)
        identifier = c.digest(f"whole-48/{name}/{address}")
        views = (
            [0, 1]
            if name in ("bipar", "d-train", "m-train")
            else [int(identifier[0], 16) % 2]
        )
        values = sorted(set(old.normal(z["text"]) for z in answers))
        d["admitted"] += 1
        yield dict(
            source=name,
            id=identifier,
            key=key,
            address=address,
            p=p,
            q=q,
            accepted=values,
            primary=r,
            views=views,
            photo=photo,
        )


def main():
    t, b = w.begin(
        "roster",
        w.R / "reserve.py",
        s.file("panels"),
        s.BIPAR / "data.json",
        s.TRAIN,
        *w.EXTRA,
        old.GATE,
        "research/novel_pages/reserve.py",
        "research/unseen_exams/source.py",
        "research/whole_passage/study.py",
        *(source.source(k) for k in ("d-train", "m-train")),
    )
    meta = s.load("panels", w.SPLIT[0])
    held = list(c.consume(panels.ORDER, meta["record"]))
    assert len(held) == 275
    qs, bad = rejector(held)
    stats = defaultdict(Counter)
    items = list(admit(records(), old.guard(), qs, bad, stats))
    assert len(set(r["id"] for r in items)) == len(items)
    assert all(not bad(r["p"]) and old.normal(r["q"]) not in qs for r in items)
    for q in stats.values():
        assert q["supplied"] * 2 == sum(q.values())
    assert len(stats) == 5 and all(q["admitted"] for q in stats.values())
    print(dict(stats), flush=True)
    w.emit(
        "roster",
        t,
        b,
        panels=w.SPLIT[0],
        files={FILE.name: c.rows(FILE, items)},
        stats=dict(stats),
        passages=len(set(r["p"] for r in items)),
        count=len(items),
        views=sum(len(r["views"]) for r in items),
        evaluation_overlap=0,
        printed_labels=False,
    )


if __name__ == "__main__":
    main()
