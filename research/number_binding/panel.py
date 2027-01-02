"""Choose a title once and seal the questions before the application starts."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import re
import sys
from . import study as s
from .study import c
from research.open_reading.corpus import FILES
from research.paper_caption import read


def H(*xs):
    assert all("\0" not in x for x in xs)
    return c.digest("\0".join(xs).encode())


def mention(p, q):
    question = q["question"]
    if not (1 <= len(question) <= 124 and question.strip() and q["answers"]):
        return None
    answer = q["answers"][0]["text"].strip()
    if not (0 < len(answer) <= 24 and p.count(answer) == 1):
        return None
    runs = list(re.finditer("[0-9]+", answer))
    if len(runs) != 1:
        return None
    run = runs[0]
    z = run.group()
    if len(answer) - len(z) > 8:
        return None
    index = p.index(answer)
    start = index + run.start()
    occurrences = list(re.finditer("(?<![0-9])" + z + "(?![0-9])", p))
    if len(occurrences) != 1 or occurrences[0].start() != start:
        return None
    return dict(
        id=str(q["id"]),
        q=question,
        gold=answer,
        run=z,
        index=index,
        start=start,
        pattern=answer[: run.start()] + "#" + answer[run.end() :],
    )


def options(title, p, questions):
    if not p or len(p) > 800:
        return
    ok = [x for q in questions if (x := mention(p, q))]
    for a, b in combinations(ok, 2):
        if (
            a["q"].strip().casefold() == b["q"].strip().casefold()
            or a["run"] == b["run"]
        ):
            continue
        if any(x["run"] in y["q"] for x in (a, b) for y in (a, b)):
            continue
        if max(a["index"], b["index"]) < min(
            z["index"] + len(z["gold"]) for z in (a, b)
        ):
            continue
        yield dict(
            title=H(title),
            uid=H(a["id"], b["id"]),
            same=a["pattern"] == b["pattern"],
            equal=len(a["run"]) == len(b["run"]),
            p=p,
            items=[a, b],
        )


def exchange(row):
    p = row["p"]
    cites = sorted(row["items"], key=lambda a: a["start"])
    for src, other in (cites[::-1], cites):
        i = src["start"]
        j = i + len(src["run"])
        assert p[i:j] == src["run"]
        p = p[:i] + other["run"] + p[j:]
    assert p != row["p"] and len(p) == len(row["p"])
    return p


def select(lang):
    src, sha = FILES[lang]["dev"]
    cases = c.read(src, sha)["data"]
    corpus = Counter()
    elected = {}

    def rank(x):
        return not x["same"], not x["equal"], x["uid"]

    for d in cases:
        for z in d["paragraphs"]:
            corpus["paragraphs"] += 1
            current = list(options(d["title"], z["context"], z["qas"]))
            if current:
                corpus["eligible"] += 1
            for x in current:
                corpus["pairs"] += 1
                h = x["title"]
                if h not in elected or rank(x) < rank(elected[h]):
                    elected[h] = x
    corpus["titles"] = len(elected)
    rows = [dict(elected[h], lang=lang) for h in sorted(elected)[:30]]
    assert len({x["p"] for x in rows}) == len(rows)
    return rows, dict(
        corpus,
        count=len(rows),
        matching=sum(x["same"] for x in rows),
        equal=sum(x["equal"] for x in rows),
        source=sha,
    )


def paper():
    public = c.read(s.EARLY, s.PAPER)
    text, image, box = read.caption(
        Path("../ImagizedLanguageModel/artifacts/puro_2b_sources/puro-2b-v2.pdf")
    )
    assert (
        list(box) == public["box"]
        and c.digest(image) == public["picture"]
        and c.digest(text.encode()) == public["reading"]
    )
    root = read.W / "desktop"
    x = public["live"]
    files = {"paragraph.png": image}
    for key in ("text", "image", "changed"):
        loc = x["swap"] if key == "changed" else x["extractions"][key]["packet"]
        files[key + ".eqr"] = c.check(root / (key + ".eqr"), loc).read_bytes()
    return dict(
        zip(
            read.CASES,
            [
                {"file": "paragraph.png"},
                text,
                {"file": "image.eqr"},
                {"file": "text.eqr"},
                {"file": "changed.eqr"},
            ],
            strict=True,
        )
    ), files


def requests(cases):
    jobs = []
    meta = []

    def duel(page, q, k):
        modes = ("quick", "answer") if len(jobs) % 4 == 0 else ("answer", "quick")
        for mode in modes:
            jobs.append(dict(mode=mode, page=page, question=q))
            meta.append({**k, "mode": mode})

    pages, files = paper()
    for name, v in pages.items():
        for z in range(2):
            duel(v, read.ask(z + 1), dict(k=-1, q=z, form=name))
    for k, row in enumerate(cases):
        changed = exchange(row)
        for form, p in [("original", row["p"]), ("edited", changed)]:
            for i, u in enumerate(row["items"]):
                duel(p, u["q"], dict(k=k, q=i, form=form))
    for key, data in files.items():
        addr = s.W / key
        if addr.exists():
            assert addr.read_bytes() == data
        else:
            addr.write_bytes(data)
    return jobs, meta, {f: c.digest(v) for f, v in files.items()}


def encoded(jobs):
    return b"".join(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode() + b"\n" for x in jobs
    )


def main(pin):
    assert pin == s.PLAN
    t, b, _ = s.begin("panel")
    cases = []
    sizes = {}
    for lang in ("en", "zh"):
        add, sizes[lang] = select(lang)
        cases.extend(add)
    jobs, meta, files = requests(cases)
    assert len(jobs) == len(meta) == 20 + 8 * len(cases) <= 500
    files[s.PANEL] = c.rows(s.W / s.PANEL, cases)
    files[s.TASKS] = c.install(s.W / s.TASKS, lambda f: f.write(encoded(jobs)))
    print(sizes, len(jobs))
    s.close(
        "panel",
        t,
        b,
        files,
        roster=[
            {k: x[k] for k in ("lang", "same", "equal", "uid", "title")}
            | {"source": H(x["p"]), "edited": H(exchange(x))}
            for x in cases
        ],
        counts=sizes,
        jobs=len(jobs),
        manifest=c.digest(encoded(meta)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
