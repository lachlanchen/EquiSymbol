"""Load the original releases. Only the problem side passes to generation."""

from collections import Counter
from pathlib import Path
import json
import re
import unicodedata
from urllib.request import urlopen

from equisymbol.written_numbers.forms import tidy
from .study import c

ROOT = c.HOME / "corpus" / "supervised"
PUBLIC = Path(".local/public-qa-v1/raw")
FILE = ROOT / "GSM-Symbolic" / "test.jsonl"
REVISION = "93b5b3758d9d9841ffe81d6cd2ae2b030685b078"
URL = f"https://huggingface.co/datasets/apple/GSM-Symbolic/resolve/{REVISION}/main/test.jsonl"
TRAIN = ROOT / "arithmetic" / "main" / "train-00000-of-00001.parquet"
EN = PUBLIC / "mgsm_en.tsv"
ZH = PUBLIC / "mgsm_zh.tsv"
PINS = {
    FILE: "945055837b232bd9b56827b1e3a5aa019075f29e8ba4669d9a9df8b4439a291f",
    EN: "50021d0f28cc957edcb44e7806425b1c7fbd648ddcb9e0a8ec689d10e57d40fa",
    ZH: "b2fa63151022370a0de1f4211c8c284eae74b0f5a3b003b1d5982c0d4a73f661",
    TRAIN: "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
}
SIZES = {"symbolic": (100, 4), "en": (250, 1), "zh": (250, 1)}


def fetch():
    if not FILE.exists():
        with urlopen(URL, timeout=120) as response:
            data = response.read(6233678)
        if c.digest(data) != PINS[FILE]:
            raise ValueError("GSM-Symbolic release changed")
        c.install(FILE, lambda f: f.write(data))
    for path in PINS:
        c.check(path, PINS[path])


def identifier(text):
    return c.digest(
        "".join(
            ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum()
        )
    )


def number(solution):
    _, sep, result = solution.rpartition("####")
    result = result.strip().replace(",", "")
    if not sep or not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", result):
        raise ValueError("Missing numeric label")
    return result


def publisher():
    """Keep all variants together. No de-duplication based on answer values."""
    data = {}
    with c.check(FILE, PINS[FILE]).open("rb") as stream:
        for i, line in enumerate(stream):
            rec = json.loads(line)
            k = rec["id"], rec["instance"]
            if k in data:
                raise ValueError("Duplicate symbolic example")
            data[k] = i, rec
    assert set(data) == {(i, j) for i in range(100) for j in range(50)}
    for i in range(100):
        cells = [data[i, j] for j in range(4)]
        assert len({(r["original_id"], r["original_question"]) for _, r in cells}) == 1
        for j, (index, r) in enumerate(cells):
            yield (
                "symbolic",
                i,
                j,
                index,
                tidy(r["question"]),
                number(r["answer"]),
                identifier(r["original_question"]),
            )
    for name, path in (("en", EN), ("zh", ZH)):
        lines = c.check(path, PINS[path]).read_text("utf-8").splitlines()
        assert len(lines) == 250
        for i, line in enumerate(lines):
            question, answer = line.split("\t")
            q = tidy(question)
            yield name, i, 0, i, q, number("#### " + answer), identifier(q)


def population():
    questions = []
    labels = []
    totals = Counter()
    exclude = set()
    original = set()
    translated = {}
    for code, group, variant, index, q, answer, base in publisher():
        label = f"{code}.{group}.{variant}"
        assert q
        if code == "symbolic":
            original.add(base)
        if code == "en":
            translated[group] = (answer, base)
        elif code == "zh":
            assert answer == translated[group][0]
        totals[code] += 1
        questions.append(
            dict(
                key=label,
                corpus=code,
                group=group,
                instance=variant,
                index=index,
                language="zh" if code == "zh" else "en",
                text=q,
                source=c.digest(q),
                template=base,
            )
        )
        labels.append(dict(key=label, answer=answer))
        exclude.update([identifier(q), base])
    assert len(questions) == len(labels) == len({r["key"] for r in questions}) == 900
    assert totals == {k: n * m for k, (n, m) in SIZES.items()}
    assert len(original) == 100
    overlaps = len(original.intersection(v[1] for v in translated.values()))
    assert overlaps == 18
    return (
        questions,
        labels,
        exclude,
        dict(
            counts=totals,
            templates=len(original),
            mgsm_overlap=overlaps,
            matched_translations=len(translated),
        ),
    )


def classroom():
    import pyarrow.parquet as pq

    data = pq.read_table(
        c.check(TRAIN, PINS[TRAIN]), columns=["question", "answer"], use_threads=False
    )
    assert len(data) == 7473
    for i, q in enumerate(data.to_pylist()):
        yield i, tidy(q["question"]), q["answer"]
