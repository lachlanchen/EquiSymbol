"""Choose the preregistered panels before adaptation. Private text stays local."""

from collections import Counter, defaultdict
from functools import lru_cache
import unicodedata

import numpy as np

from equisymbol.visual_dialogue import surface
from research.ink_prediction import study as ink
from research.printed_language import grade as pilot, study as paper, project
from research.visual_dialogue import common as c, prepare
from . import draw, study as s

FILES = dict(
    train=pilot.CMRC,
    dev="e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f",
    trial="f3fae95b57da8e03afb2b57467dd221417060ef4d82db13bf22fc88589f3a6f3",
)
ORIGINAL = s.PARENT / "data/raw/cmrc2018"
LEGACY = c.HOME / "reading-transfer/cohort"
FITTING = s.W / "fitting.jsonl.gz"
RESERVED = s.W / "reserved.jsonl.gz"
ANSWERS = s.W / "spans.jsonl.gz"
BASE = "reading-transfer/population.json"


def fields(p):
    return c.normalize(p["context"]), [c.normalize(q["question"]) for q in p["qas"]]


def blocks():
    source = c.read(c.E / "training.json", ink.TRAIN)
    prior = set()
    for i, r in enumerate(c.consume(c.W / "training.jsonl.gz", source["training"])):
        for name in ("question", "page"):
            if isinstance(r.get(name), str):
                t = r[name]
                prior.update(
                    c.normalize(a)
                    for a in (
                        t,
                        t.removeprefix(c.COPY["zh"]),
                        t.removeprefix(c.COPY["en"]),
                    )
                )
    assert i + 1 == 32768
    prior.discard("")
    old = c.read(
        s.PARENT / "artifacts" / project.SOURCES["fixed_cells"] / "references.json",
        pilot.KEYS,
    )
    ids = {r["source_id"]: r for r in old["reference_rows"] if r["kind"] == "qa"}
    assert len(ids) == 32
    return prior, ids


def wordsplit(seq, n=48):
    for i in range(len(seq) - n + 1):
        yield seq[i : i + n]


def normalized_pages(p):
    return "".join(c.normalize(p).split())


def catalogue():
    src = {
        k: c.read(ORIGINAL / f"cmrc2018_{k}.json", pin)["data"]
        for k, pin in FILES.items()
    }
    train = src["train"]
    blocked = defaultdict(set)
    original = set()
    pages = set()
    for split in ("dev", "trial"):
        for article in src[split]:
            blocked[c.normalize(article["title"])].add(split)
            for p in article["paragraphs"]:
                page, questions = fields(p)
                original.update((page, *questions))
                pages.add(normalized_pages(page))
    from_course, ids = blocks()
    bypilot = {}
    for article in train:
        for p in article["paragraphs"]:
            for q in p["qas"]:
                if q["id"] in ids:
                    r = ids[q["id"]]
                    assert (
                        q["question"] == r["question"]
                        and c.digest(pilot.normalized(p["context"])) == r["group"]
                    )
                    blocked[c.normalize(article["title"])].add("pilot")
                    original.update(map(c.normalize, (r["question"], p["context"])))
                    bypilot[r["id"]] = (p["context"], r["question"])
                    pages.add(normalized_pages(p["context"]))
    assert len(bypilot) == 32
    checked = 0
    for record in project.source_records():
        if (
            record["layout"] == "fixed_cells"
            and record["original_case"].endswith("_normal")
            and record["original_case"].startswith("qa_")
        ):
            args = bypilot[record["original_case"].removesuffix("_normal")]
            im = draw.page(*args, "fixed_cells")
            published = project.image(record)
            assert im.size == published.size and im.tobytes() == published.tobytes()
            checked += 1
    assert checked == 32
    lookup = defaultdict(list)
    titles = set()
    for article in train:
        t = c.normalize(article["title"])
        titles.add(t)
        if not t:
            blocked[t].add("no_title")
        for p in article["paragraphs"]:
            page, qs = fields(p)
            if set([page, *qs]) & original:
                blocked[t].add("dev_field")
            if set([page, *qs]) & from_course:
                blocked[t].add("adaptation")
            for q in p["qas"]:
                lookup[q["question"]].append((t, p["context"], q))
    return (
        lookup,
        {k: v for k, v in blocked.items() if k in titles},
        pages,
        dict(
            pilot_reprints=checked,
            articles=len(titles),
            blocked_articles=len(titles.intersection(blocked)),
            overlap_by_reason=Counter(y for t in titles for y in blocked.get(t, ())),
        ),
    )


def stored():
    pins = c.source(BASE)["private"]
    pairs = np.load(
        c.check(LEGACY / "pairs.npy", pins["pairs.npy"]), allow_pickle=False
    )
    assert pairs.shape == (45842, 2)
    rows = {
        i: r
        for i, r in enumerate(
            c.consume(LEGACY / "rows.jsonl.gz", pins["rows.jsonl.gz"])
        )
        if r["corpus"] == "CMRC"
    }
    for i, j in pairs.tolist():
        if i in rows and j in rows:
            a, b = sorted((i, j))
            yield (a, b), (rows[a], rows[b])


def trace(r, lookup):
    start = r["start"]
    off, w = divmod(r["sites"][0], 96)
    i = start + off
    candidates = []
    for t, p, q in lookup[r["question"]]:
        if not p.startswith(r["passage"], start):
            continue
        a = p[i : i + w + 1]
        if len(a) != w + 1:
            continue
        if any(ans["answer_start"] == i and ans["text"] == a for ans in q["answers"]):
            candidates.append(
                (t, p, dict(source=q["id"], question=q["question"], answer=a, offset=i))
            )
    if len(candidates) != 1:
        raise ValueError("ambiguous_source" if candidates else "missing_source")
    return candidates[0]


def clean(page, a, b):
    questions = [a["question"], b["question"]]
    if c.normalize(questions[0]) == c.normalize(questions[1]):
        raise ValueError("repeated_question")
    if a["answer"] == b["answer"]:
        raise ValueError("same_answer")
    first, second = sorted((a, b), key=lambda x: x["offset"])
    if first["offset"] + len(first["answer"]) > second["offset"]:
        raise ValueError("intersecting_answers")
    for q in (a, b):
        z = q["answer"]
        if not z.strip():
            raise ValueError("empty")
        if page.find(z) != q["offset"] or page.rfind(z) != q["offset"]:
            raise ValueError("repeated_answer")
        if any(c.normalize(z) in c.normalize(u) for u in questions):
            raise ValueError("answer_in_question")
    for ch in page + "".join(questions):
        if unicodedata.category(ch).startswith("C") and ch not in "\t\r\n":
            raise ValueError("control")
    for style in draw.LAYOUTS:
        for q in questions:
            draw.page(page, q, style, False)
        if len(questions[0]) == len(questions[1]) and all(
            x == y
            or (
                draw.tile(x, style).size == draw.tile(y, style).size
                and draw.tile(x, style).tobytes() == draw.tile(y, style).tobytes()
            )
            for x, y in zip(*questions, strict=True)
        ):
            raise ValueError("same_ink")


def check_targets(index):
    alphabet = index.joint.alphabet
    book = index.book()

    @lru_cache(None)
    def encode(z):
        try:
            y = prepare.target(alphabet, z)
        except ValueError:
            raise ValueError("answer_path") from None
        if len(y) > 48:
            raise ValueError("response_length")
        seq = [surface.Stroke(alphabet.action(i), "word", 1) for i in y[:-1]]
        if (
            tuple(book.receive(a) for a in seq) != y[:-1]
            or alphabet.spelling.bytes(book.render(seq)).decode() != z
        ):
            raise ArithmeticError("Output image failed the action round trip")
        return y

    return encode


def example(address, rows, lookup, blocked, encode):
    (label, p, a), (other, u, b) = [trace(r, lookup) for r in rows]
    if p != u or other != label:
        raise ValueError("different_pages")
    if label in blocked:
        raise ValueError("blocked_article")
    clean(p, a, b)
    for q in (a, b):
        q["labels"] = encode(q["answer"])
    x, y = address
    return dict(
        id=c.digest(f"twin-pair-1200793/{x}/{y}"),
        pair=list(address),
        article=c.digest("twins-1200793/" + label),
        passage=p,
        examples=[a, b],
    )


def reserve(candidates, pages):
    counts = Counter()
    unique = {}
    articles = {}
    for r in sorted(candidates, key=lambda x: x["id"]):
        normalized = c.normalize(r["passage"])
        if normalized in unique:
            counts["redundant_pair"] += 1
            continue
        unique[normalized] = r
        articles.setdefault(r["article"], r)
    titles = sorted(articles)[:96]
    test = [articles[t] for t in titles]
    used = {c.normalize(q["question"]) for r in test for q in r["examples"]}
    held = {normalized_pages(r["passage"]) for r in test}
    spans = {w for z in pages | held for w in wordsplit(z)}
    training = []
    for r in unique.values():
        if r["article"] in titles:
            counts["reserved_article"] += 1
        elif any(c.normalize(q["question"]) in used for q in r["examples"]):
            counts["reserved_question"] += 1
        elif any(w in spans for w in wordsplit(normalized_pages(r["passage"]))):
            counts["shared_48"] += 1
        elif len(training) >= 1536:
            counts["beyond_cap"] += 1
        else:
            training.append(r)
    assert len(training) + sum(counts.values()) == len(candidates)
    assert len({c.normalize(r["passage"]) for r in test + training}) == len(
        training
    ) + len(test)
    assert not set(titles).intersection(r["article"] for r in training)
    return (
        test,
        training,
        counts,
        dict(distinct_pages=len(unique), eligible_articles=len(articles)),
    )


def main():
    t = s.begin("pairs")
    assert s.QA == paper.QA
    bindings = s.bind(
        s.R / "pairs.py",
        s.R / "draw.py",
        c.BASE / BASE,
        c.E / "training.json",
        paper.R / "project.py",
        paper.R / "grade.py",
        paper.R / "study.py",
        c.R / "prepare.py",
    )
    lookup, blocked, pages, counts = catalogue()
    encode = check_targets(surface.partner())
    candidates = []
    errors = Counter()
    for i, (address, rows) in enumerate(stored()):
        try:
            r = example(address, rows, lookup, blocked, encode)
        except ValueError as e:
            errors[str(e)] += 1
        else:
            candidates.append(r)
    assert len(candidates) + sum(errors.values()) == i + 1
    print("CMRC", i + 1, dict(errors), flush=True)
    test, train, selection, n = reserve(candidates, pages)
    cases, targets = [], []
    for j, r in enumerate(test):
        cases.append(
            {
                **r,
                "ordinal": j,
                "examples": [
                    dict(source=q["source"], question=q["question"])
                    for q in r["examples"]
                ],
            }
        )
        targets.append(
            dict(
                id=r["id"],
                answers=[
                    dict(answer=q["answer"], source=q["source"], offset=q["offset"])
                    for q in r["examples"]
                ],
            )
        )
    assert all(not x.exists() for x in (FITTING, RESERVED, ANSWERS))
    files = {
        file.name: c.rows(file, rows)
        for file, rows in [(FITTING, train), (RESERVED, cases), (ANSWERS, targets)]
    }
    s.publish(
        "pairs",
        t,
        bindings,
        files=files,
        source_hashes=FILES,
        reference_sha=pilot.KEYS,
        face=draw.DIGEST,
        original=counts,
        examined=i + 1,
        filters=errors,
        selection=selection,
        **n,
        fitting=len(train),
        train_articles=len({r["article"] for r in train}),
        reserved=len(test),
        trained_questions=2 * len(train),
        reserved_questions=2 * len(test),
        eligible=len(train) >= 256 and len(test) >= 48,
        roster=[dict(id=r["id"], article=r["article"]) for r in test],
    )


if __name__ == "__main__":
    main()
