"""Release only the anonymous source roster and counts. Do not request the test split."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import unicodedata
from zipfile import ZipFile

from research.answer_transfer.printer import Typesetter
from . import study as s
from .study import c


def norm(txt):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", txt).casefold())


def reserve_question(q):
    return int(c.digest(norm(q)), 16) % 5 == 0


def flat(txt):
    return "".join(" " if k.isspace() else k for k in txt)


def rows(name, expected):
    data = c.read(s.W / (name + ".json"), expected)["data"]
    for article in data:
        title = c.digest(norm(article["title"]))
        for b in article["paragraphs"]:
            page = flat(b["context"])
            assert page.strip() and len(page) <= 4096
            for r in b["qas"]:
                q = flat(r["question"])
                assert q.strip() and len(q) <= 256
                answer = set()
                for t in r["answers"]:
                    a = t["answer_start"]
                    text = t["text"]
                    assert (
                        text.strip()
                        and a >= 0
                        and b["context"][a : a + len(text)] == text
                    )
                    span = (a + len(text) - len(text.lstrip()), a + len(text.rstrip()))
                    assert page[slice(*span)] == flat(text.strip())
                    answer.add(span)
                yield dict(
                    id=r["id"], title=title, page=page, question=q, spans=sorted(answer)
                )


def history(test):
    docs = [
        c.read(c.BASE / n, p)
        for n, p in [
            ("answer-address/course.json", s.ARTICLES),
            ("return-value/course.json", s.NUMBERS),
        ]
    ]
    past = c.consume(
        c.HOME / "answer-address/train-strings.gz", docs[0]["files"]["train-strings.gz"]
    )
    probes = c.consume(
        c.HOME / "return-value/train/probes.gz", docs[1]["files"]["train/probes.gz"]
    )
    h = Counter()
    seen = set()
    qs = set()
    for source, p, q in past:
        seen.add(p)
        qs.add(q)
        h[source] += 1
    for v in probes:
        seen.add(c.identity(v["passage"]))
        qs.add(c.identity(v["question"]))
        h["further"] += 1
    return dict(
        lessons=h,
        source_exact=sum(c.identity(r["page"]) in seen for r in test),
        question_exact=sum(c.identity(r["question"]) in qs for r in test),
        normalisation="NFKC casefold delete whitespace",
    )


def split(train, test):
    def titles(rows):
        return {r["title"] for r in rows}

    tq = {norm(r["question"]) for r in train}
    evals = {norm(r["page"]) for r in test}
    eligible = []
    counts = Counter()
    for r in train:
        repeated = norm(r["page"]) in evals
        held = reserve_question(r["question"])
        counts["passage_overlap"] += repeated
        counts["withheld"] += held
        if not held and not repeated:
            eligible.append(r)
    seen = {norm(r["question"]) for r in eligible}
    assert titles(train).isdisjoint(titles(test))
    return (
        eligible,
        seen,
        dict(
            training=len(train),
            evaluation=len(test),
            held_counts=counts,
            retained=len(eligible),
            development_titles=len(titles(test)),
            fit_titles=len(titles(eligible)),
            title_overlap=0,
            previous_question_match=sum(norm(r["question"]) in tq for r in test),
            unseen=sum(norm(r["question"]) not in seen for r in test),
            course_unique_questions=len(seen),
            long=sum(all(b - a > 96 for a, b in r["spans"]) for r in test),
        ),
    )


def extras(fit):
    seen = set()
    for r in sorted(fit, key=lambda r: c.digest(r["id"])):
        key = r["page"], r["question"]
        if key not in seen:
            seen.add(key)
            yield r
        if len(seen) == 128:
            return


def render(press, txt):
    im, points = press.print(txt)
    out = BytesIO()
    im.save(out, format="PNG")
    assert len(points) == len(txt)
    return out.getvalue(), [list(p.center) if p.visible else None for p in points]


def main(pin):
    assert pin == s.PLAN
    ts = c.check(s.W / "train.json", s.TRAIN)
    ev = c.check(s.W / "dev.json", s.DEV)
    press = Typesetter("en")
    tick, bindings = s.begin(
        "selection",
        ts,
        ev,
        c.BASE / "answer-address/course.json",
        c.BASE / "return-value/course.json",
        s.R / "selection.py",
        "research/answer_transfer/printer.py",
        press.path,
    )
    train = list(rows("train", s.TRAIN))
    dev = list(rows("dev", s.DEV))
    assert (
        len(train) == len({r["id"] for r in train}) == 17056
        and len(dev) == len({r["id"] for r in dev}) == 3809
    )
    fit, seen, counts = split(train, dev)
    assert counts["development_titles"] == 20
    known = history(dev)
    pics = list(extras(fit))
    kinds = Counter()
    owned = {}
    files = {}
    lesson_file = s.W / "practice.jsonl"
    with lesson_file.open("x", encoding="utf-8") as out:
        for r in fit:
            print(
                json.dumps(
                    dict(
                        page=r["page"],
                        question=r["question"],
                        answers=[dict(start=a, stop=b) for a, b in r["spans"]],
                    ),
                    ensure_ascii=False,
                ),
                file=out,
            )
        folder = s.W / "print"
        folder.mkdir()
        for r in pics:
            fields = {}
            for k in ("page", "question"):
                raw, _ = render(press, r[k])
                file = "print/" + c.digest(raw) + ".png"
                fields[k] = dict(file=file)
                if file not in files:
                    files[file] = c.install(s.W / file, lambda f: f.write(raw))
            answers = sorted(set(r["page"][a:b] for a, b in r["spans"]))
            print(
                json.dumps(dict(**fields, answers=answers), ensure_ascii=False),
                file=out,
            )
    assert len(pics) == 128
    files[lesson_file.name] = c.sha(lesson_file)
    inputs = []
    keys = []
    with ZipFile(s.W / "inputs.zip", "x") as z:
        for i, r in enumerate(dev):
            uid = c.digest(r["id"])
            actual = {k: r[k] for k in ("question", "page")}
            images = {}
            for k, x in actual.items():
                if x not in owned:
                    if press.supports(x):
                        raw, points = render(press, x)
                        code = c.digest(raw)
                        z.writestr(code + ".png", raw)
                        owned[x] = code, points
                    else:
                        owned[x] = None, None
                    kinds[k] += 1
                images[k] = owned[x][0]
            inputs.append(dict(i=i, id=uid, **actual, png=images))
            keys.append(
                dict(
                    i=i,
                    id=uid,
                    group=r["title"],
                    seen=norm(r["question"]) in seen,
                    spans=r["spans"],
                    centres=owned[r["page"]][1],
                )
            )
    counts["missing_picture"] = sum(not all(x["png"].values()) for x in inputs)
    counts["empty_answers"] = sum(not x["spans"] for x in keys)
    counts["printed"] = kinds
    assert counts["empty_answers"] == 0
    files["inputs.zip"] = c.sha(s.W / "inputs.zip")
    for name, items in [("inputs.gz", inputs), ("keys.gz", keys)]:
        files[name] = c.rows(s.W / name, items)
    ok = (
        len(fit) >= 8000
        and counts["development_titles"] >= 16
        and counts["unseen"] >= 256
    )
    s.finish(
        "selection",
        tick,
        bindings,
        counts=counts,
        known=known,
        pictured=len(pics),
        verified=True,
        eligible=ok,
        files=files,
        source_order=c.digest("".join(x["id"] for x in inputs)),
        font=Path(press.path).name,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
