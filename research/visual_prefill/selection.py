"""Separate held answer keys from the five test rosters and the training split."""

from collections import Counter
from collections import defaultdict
from decimal import Decimal
import re
import sys

import pyarrow.parquet as pq

from equisymbol.visual_dialogue import ink, prompt
from research.visual_dialogue import prepare
from research.print_reading import selection as earlier
from . import sources as s, learn
from .sources import c, C, E, W

METHOD = "1df2cc028bafd5a5e57ea82bd9401e2cbf013e4aa09069a5c38607b823cbe2ba"
IMAGES = "47387d7d5253a9f798cce5db7f7fa8c7a977c5416d804c9dd2b947835024cb5a"
PUBLISHERS = "f8d49f925cd8b5b93a0b1d80ec19915b37e544068a02619df33553a24f5ec7ee"
old = earlier.old
EXTRA = {
    str(earlier.BASE / k / "train-00000-of-00001.parquet"): v
    for k, v in [
        (
            "book/main",
            "98148f8a54e62eb862346a75192d5fb824d6cbb68f2f59aecd793d39ecb5cd8b",
        ),
        (
            "everyday/data",
            "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167",
        ),
        (
            "chinese/c3",
            "03c0c92fcb9b88b127a2d57d674c1f246beebdaeba80c68728a7d1755b83c22a",
        ),
    ]
}
GROUPS = ("svamp", "ceval", "en", "zh", "science")
LABELS = ("ceval", "science")
INSTRUCTIONS = {
    **earlier.INSTRUCTIONS,
    "svamp": earlier.INSTRUCTIONS["en"],
    "ceval": "请只回答选项的字母。",
}
BOOKS = (
    "books",
    "hanziyuan",
    "unihan",
    "shuowen",
    "roots",
    "parts",
    "affixes",
    "origin",
)
QUOTAS = dict(
    gsm=3072,
    ape=3072,
    openbook=1536,
    sciq=1536,
    c3=3072,
    book=1024,
    reading=1024,
    translate=1024,
    dialogue=1024,
)
KEYS = ("train", "questions", "keys")


def rank(part, key):
    return c.digest(f"{learn.SEED}/{part}/{key}")


def parquet(path):
    yield from pq.read_table(path, use_threads=False).to_pylist()


def qualified_choices(q, options, answer):
    if (
        not isinstance(q, str)
        or not 1 <= len(q.strip())
        or len(options) != 4
        or len(set(options)) != 4
    ):
        return False
    return answer in ("A", "B", "C", "D") and all(
        isinstance(v, str) and v.strip() for v in options
    )


def listed(q, options):
    return "\n".join([q] + [k + ". " + v for k, v in zip("ABCD", options, strict=True)])


def evaluation(group):
    if group == "svamp":
        for i, r in enumerate(c.read(s.D / "SVAMP.json")):
            q = r["Body"].strip() + " " + r["Question"].strip()
            ans = Decimal(str(r["Answer"]))
            assert ans.is_finite()
            yield earlier.question(str(r["ID"]), q, q, "en", format(ans, "f"), i)
    elif group == "ceval":
        for subject in s.SUBJECTS:
            for i, r in enumerate(parquet(s.D / (subject + ".parquet"))):
                key = f"{subject}/{r['id']}"
                q = r["question"]
                opts = [r[k] for k in "ABCD"]
                ok = qualified_choices(q, opts, r["answer"])
                yield dict(
                    id=key,
                    question=q,
                    text=listed(q, opts) + "\n" + INSTRUCTIONS[group] if ok else "",
                    answer=r["answer"] if ok else None,
                    ordinal=i,
                )
    else:
        yield from earlier.candidates(group)


def acceptable(q):
    return (
        bool(q)
        and len(q) <= 1500
        and "<|" not in q
        and q == prompt.drawable(q)
        and all(ink.supported(q, serif=x) for x in (True, False))
    )


def training_sources(material):
    for i, r in enumerate(parquet(earlier.EN)):
        q = r["question"]
        derivation, sep, value = r["answer"].rpartition("####")
        valid = sep and earlier.number(value) is not None and derivation.strip()
        steps = re.sub(r"<<[^<>]*>>", "", derivation).strip()
        yield (
            "gsm",
            i,
            q,
            q + "\n" + INSTRUCTIONS["en"],
            (steps + "\n" + value.strip()) if valid else None,
            None,
        )
    with (old.DATA / "train.ape.json").open("rb") as src:
        for i, line in enumerate(src):
            r = c.orjson.loads(line)
            check = old.math_eligible(r)
            q = r["original_text"]
            yield (
                "ape",
                i,
                q,
                (q + "\n" + INSTRUCTIONS["zh"]) if check else None,
                check[2][1] if check else None,
                None,
            )
    book, daily, Chinese = EXTRA
    for i, r in enumerate(parquet(book)):
        q = r["question_stem"]
        choices = r["choices"]
        valid = choices["label"] == list("ABCD") and qualified_choices(
            q, choices["text"], r["answerKey"]
        )
        yield (
            "openbook",
            i,
            q,
            old.stem(r) + "\n" + INSTRUCTIONS["science"],
            r["answerKey"] if valid else None,
            None,
        )
    for i, r in enumerate(parquet(daily)):
        q = r["question"]
        options = sorted(
            ["correct_answer", "distractor1", "distractor2", "distractor3"],
            key=lambda v: rank("labels", f"{i}/{v}"),
        )
        y = "ABCD"[options.index("correct_answer")]
        values = [r[k] for k in options]
        valid = qualified_choices(q, values, y)
        yield (
            "sciq",
            i,
            q,
            listed(q, values) + "\n" + INSTRUCTIONS["science"] if valid else None,
            y if valid else None,
            None,
        )
    for i, r in enumerate(parquet(Chinese)):
        question = r["question"]
        opts = r["choice"]
        q = "\n".join([*r["context"], question])
        y = None
        if len(opts) == 4 and r["answer"] in opts:
            y = "ABCD"[opts.index(r["answer"])]
        valid = qualified_choices(q, opts, y)
        yield (
            "c3",
            i,
            q,
            listed(q, opts) + "\n" + INSTRUCTIONS["ceval"] if valid else None,
            y if valid else None,
            None,
        )
    for i, r in enumerate(material):
        part = r["task"]
        if part not in ("book", "reading", "translate", "dialogue"):
            continue
        if r.get("file"):
            continue
        page = r.get("page")
        q = r["question"] if not page else page + "\n\n" + r["question"]
        yield part, i, q, q, r["answer"], r["source"]


def screen(group, materials, seen, patterns):
    tests = []
    prohibited = set()
    stats = Counter()
    for r in evaluation(group):
        stats["total"] += 1
        if not r["answer"] or not r["question"] or not old.clean(r["question"]):
            stats["eligibility"] += 1
            continue
        key = old.clean(r["question"])
        prohibited.add(key)
        if key in seen:
            stats["seen"] += 1
        elif not acceptable(r["text"]):
            stats["glyph_or_size"] += 1
        else:
            tests.append(r)
    hidden = {v for h in old.hits(tests, materials) for v in h["identities"]}
    taken = []
    for r in sorted(tests, key=lambda r: rank("held/" + group, r["id"])):
        key = old.clean(r["question"])
        if key in seen:
            stats["duplicate"] += 1
        elif r["id"] in hidden:
            stats["inside_training"] += 1
        elif len(taken) >= 256:
            stats["reserve"] += 1
        else:
            taken.append(
                dict(
                    r,
                    group=group,
                    masked=old.clean(r["question"], pattern=True) in patterns,
                )
            )
            seen.add(key)
            stats["selected"] += 1
    assert len(taken) >= 128 and 2 * stats["total"] == sum(stats.values()), (
        group,
        stats,
    )
    stats["selected_masked"] = sum(r["masked"] for r in taken)
    return taken, prohibited, dict(stats)


def enrollment():
    selected = c.read(earlier.E / "selection.json", IMAGES)
    c.verify(selected["bindings"])
    pins, older, _ = old.load(earlier.PAIRED)
    extra, previous, material, history = old.references()
    archive = [*extra, *previous, *(x["question"] for x in older)]
    used = {r["stem"] for r in selected["items"]}
    before = set()
    templates = set()
    for text in earlier.repeated([*archive, *(x["question"] for x in pins)]):
        before.add(old.clean(text))
        templates.add(old.clean(text, pattern=True))
    for group in earlier.GROUPS:
        for r in earlier.candidates(group):
            if c.digest(r["question"]) in used:
                before.add(old.clean(r["question"]))
                templates.add(old.clean(r["question"], pattern=True))
    for f in EXTRA:
        for r in parquet(f):
            for text in [r.get("question", r.get("question_stem"))]:
                before.add(old.clean(text))
                templates.add(old.clean(text, pattern=True))
    evaluation_texts = {
        old.clean(q)
        for q in [
            *extra,
            *(x["question"] for x in older),
            *(r["question"] for r in history),
        ]
    }
    questions = []
    counts = {}
    for group in GROUPS:
        rows, prohibited, cnt = screen(group, material, before, templates)
        questions.extend(rows)
        evaluation_texts.update(prohibited)
        counts[group] = cnt
    assert not used.intersection(c.digest(r["question"]) for r in questions)
    assert len({old.clean(r["question"]) for r in questions}) == len(questions)
    return (
        questions,
        evaluation_texts,
        material,
        counts,
        {old.clean(x["question"]) for x in pins},
    )


def candidates(material, forbidden):
    items = {part: [] for part in QUOTAS}
    stats = {k: Counter() for k in QUOTAS}
    for part, i, q, text, ans, source in training_sources(material):
        n = stats[part]
        n["total"] += 1
        if not ans or not q or not text or not ans.strip():
            n["ineligible"] += 1
            continue
        if old.clean(q) in forbidden:
            n["held"] += 1
            continue
        ident = f"{part}/{i}"
        items[part].append(
            dict(id=ident, part=part, question=q, text=text, answer=ans, source=source)
        )
    return items, stats


def balanced_book(items, stats):
    by_source = Counter()
    for r in items:
        if r["source"] not in BOOKS:
            raise ValueError(r["source"])
        by_source[r["source"]] += 1
        if by_source[r["source"]] <= 128:
            yield r
    stats["first_pass"] = dict(by_source)
    for r in items:
        yield r


def qualify(r, proc, alphabet):
    text = r["text"]
    if not acceptable(text):
        return "glyph_or_size"
    try:
        y = list(prepare.target(alphabet, r["answer"]))
        if len(y) > 192:
            return "long_answer"
        typed = prompt.request(proc, text, as_picture=False).ids
        locations = learn.anchors(
            typed, proc.tokenizer.encode(text, add_special_tokens=False)
        )
    except ValueError:
        return "unsupported"
    r.update(y=y, anchors=locations, typed=list(typed))
    return None


def exclude(questions):
    patterns = defaultdict(list)
    for r in questions:
        q = old.clean(r["question"])
        patterns[(len(q[:10]), q[:10])].append(q)
    widths = {k[0] for k in patterns}

    def matches(text):
        data = old.clean(text)
        for w in widths:
            for i in range(len(data) - w + 1):
                for q in patterns.get((w, data[i : i + w]), ()):
                    if data.startswith(q, i):
                        return True
        return False

    return matches


def training(questions, material, forbidden, prior):
    matches = exclude(questions)
    options, stats = candidates(material, forbidden)
    seen = set()
    result = []
    proc = prepare.processor()
    alphabet = old.Alphabet.qwen(old.lexicon().alphabet.spelling)
    for part, n in QUOTAS.items():
        taken = []
        candidates_by_rank = sorted(options[part], key=lambda r: rank("fit", r["id"]))
        counted = stats[part]
        # Check the full book pool for attached meanings, then allocate quotas.
        good = []
        for row in candidates_by_rank:
            q = old.clean(row["question"])
            if q in seen:
                counted["duplicate"] += 1
                continue
            reason = qualify(row, proc, alphabet)
            if reason:
                counted[reason] += 1
                continue
            if matches(row["text"]) or matches(row["answer"]):
                counted["embedded"] += 1
                continue
            pen = int(rank("camera", row["id"]), 16)
            row.update(
                serif=bool((pen // 17) % 2),
                damage=0 if pen % 2 else 1 + (pen // 2) % 53,
                old=q in prior,
            )
            good.append(row)
            seen.add(q)
            if part != "book" and len(good) == n:
                break
        if part == "book":
            used = set()
            report = {}
            for r in balanced_book(good, report):
                if r["id"] in used:
                    continue
                taken.append(r)
                used.add(r["id"])
                if len(taken) == n:
                    break
        else:
            taken = good
        counted["selected"] = len(taken)
        counted["prior_format"] = sum(x["old"] for x in taken)
        counted["earlier_general"] = sum(x["source"] is not None for x in taken)
        print(part, dict(counted), flush=True)
        if len(taken) != n:
            raise ValueError(("Quota", part, n, len(taken)))
        result.extend(taken)
    assert len(result) == 16384 and len(set(r["id"] for r in result)) == 16384
    assert not list(
        old.hits(
            questions, [dict(question=r["text"], answer=r["answer"]) for r in result]
        )
    )
    return result, dict(stats)


def rows(pin, key):
    if key not in KEYS:
        raise ValueError(key)
    ledger = c.read(E / "selection.json", pin)
    c.verify(ledger["bindings"])
    return list(c.consume(W / (key + ".jsonl.gz"), ledger["files"][key]))


def enroll(method, publishers, prior):
    tick = c.start()
    if (method, publishers, prior) != (METHOD, PUBLISHERS, IMAGES):
        raise ValueError("Mismatched plans")
    path = E / "selection.json"
    if path.exists() or any((W / (key + ".jsonl.gz")).exists() for key in KEYS):
        raise FileExistsError(path)
    refs = {
        **c.common(),
        **EXTRA,
        **earlier.FINGERPRINTS,
        str(E / "protocol.md"): s.RULE,
        str(E / "method.md"): method,
        str(E / "publishers.json"): publishers,
        str(earlier.E / "selection.json"): prior,
        str(old.E / "selection.json"): earlier.PAIRED,
        str(c.E / "training.json"): old.TRAIN,
        str(c.E / "panel.json"): old.PANEL,
        **c.pins(
            [
                C / "selection.py",
                C / "sources.py",
                C / "learn.py",
                earlier.C / "selection.py",
                c.M / "second_look.py",
                c.R / "corpus.py",
                "research/parallel_reading/cases.py",
                *prepare.CODE,
            ]
        ),
    }
    c.verify(refs)
    original = s.restore(publishers)
    assert original["source"] == refs[str(C / "sources.py")]
    held, forbidden, material, numbers, earlier_fit = enrollment()
    print("held", numbers, flush=True)
    fit, tally = training(held, material, forbidden, earlier_fit)
    inputs, keys, items = [], [], []
    for j, r in enumerate(held):
        group = r["group"]
        identity = f"{group}/{r['id']}"
        damage = 1 + int(rank("damage", identity), 16) % 53
        inputs.append(
            dict(
                i=j,
                id=identity,
                group=group,
                text=r["text"],
                damage=damage,
                limit=16 if group in LABELS else 256,
                masked=r["masked"],
            )
        )
        keys.append(dict(id=identity, answer=r["answer"]))
        items.append(
            dict(
                id=identity,
                ordinal=r["ordinal"],
                stem=c.digest(r["question"]),
                prompt=c.digest(r["text"]),
                masked=r["masked"],
                damage=damage,
                rank=rank("held/" + group, r["id"]),
            )
        )
    c.verify(refs)
    files = {
        k: c.rows(W / (k + ".jsonl.gz"), r)
        for k, r in zip(KEYS, [fit, inputs, keys], strict=True)
    }
    print(
        "selection",
        c.save(
            path,
            dict(
                bindings=refs,
                files=files,
                counts=numbers,
                training=tally,
                answers=sum(len(r["y"]) for r in fit),
                books=Counter(x["source"] for x in fit if x["part"] == "book"),
                photos=Counter(
                    (str(r["serif"]) + "/" + str(bool(r["damage"]))) for r in fit
                ),
                items=items,
                cost=c.cost(tick),
            ),
        ),
    )


if __name__ == "__main__":
    enroll(*sys.argv[1:])
