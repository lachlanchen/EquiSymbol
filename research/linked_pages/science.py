"""Supply four unordered choices. Do not publish the original research texts."""

from collections import Counter
from pathlib import Path
import requests

from .download import c

HASH = "3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667"
SOURCE = "2c94ad3e1aafab77146f384e23536f97a4849815"
URL = f"https://huggingface.co/datasets/allenai/sciq/resolve/{SOURCE}/data/test-00000-of-00001.parquet"
TEST = Path.home() / ".cache/equisymbol/sciq" / SOURCE / "test-00000-of-00001.parquet"
TRAIN = c.HOME / "corpus/supervised/everyday/data/train-00000-of-00001.parquet"
OLD = "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167"


def fetch():
    c.check(TRAIN, OLD)
    if TEST.exists():
        return c.check(TEST, HASH)
    with requests.get(URL, timeout=(12, 90)) as resp:
        resp.raise_for_status()
        payload = resp.content
        if len(payload) != 342808 or c.digest(payload) != HASH:
            raise ValueError("SciQ publisher bytes differ")
        c.install(TEST, lambda f: f.write(payload))
    return c.check(TEST, HASH)


def visible_choices(row):
    # The four strings are presented to the renderer symmetrically. The source
    # calls one answer correct. Its name and original position never leave here.
    fields = ("distractor1", "correct_answer", "distractor3", "distractor2")
    return sorted(row[k].strip() for k in fields)


def option_order(question, choices):
    if len(choices) != 4:
        raise ValueError("Expected four answer options")
    return sorted(
        choices,
        key=lambda x: (c.digest(c.normalize(question) + "/" + c.normalize(x)), x),
    )


def rows(training, total=256):
    from pyarrow.parquet import ParquetFile

    old = ParquetFile(c.check(TRAIN, OLD)).read(columns=["question"], use_threads=False)
    prior = {c.normalize(r["question"]) for r in old.to_pylist()}
    visual = {c.normalize(r["question"]) for r in training}
    stems = set()
    for r in training:
        stems.update(c.normalize(v) for v in r["question"].splitlines() if v.strip())
    table = ParquetFile(c.check(TEST, HASH))
    records = table.read(columns=["question"], use_threads=False).to_pylist()
    if len(records) != 1000:
        raise ValueError("Unexpected test split")
    seen = set()
    indices = []
    cnt = Counter()
    for i in sorted(
        range(len(records)),
        key=lambda i: (c.digest(c.normalize(records[i]["question"])), i),
    ):
        k = c.normalize(records[i]["question"])
        status = "new"
        if k in prior:
            status = "training_question"
        elif k in visual or k in stems:
            status = "earlier_visual"
        elif k in seen:
            status = "repeated"
        seen.add(k)
        cnt[status] += 1
        if status == "new":
            indices.append(i)
    assert len(indices) >= total
    picked = indices[:total]
    cols = ["correct_answer", "distractor1", "distractor2", "distractor3"]
    choices = table.read(columns=cols, use_threads=False).take(picked).to_pylist()
    cards = []
    for i, r in zip(picked, choices, strict=True):
        question = records[i]["question"].strip()
        words = option_order(question, visible_choices(r))
        text = "\n".join(
            [question, "", *[f"{ch}. {q}" for ch, q in zip("ABCD", words, strict=True)]]
        )
        cards.append((i, text))
    return cards, dict(
        total=len(records),
        admission=cnt,
        selected=len(cards),
        sha256=HASH,
        revision=SOURCE,
        train=OLD,
        license="CC BY-NC 3.0",
    )


if __name__ == "__main__":
    print(c.sha(fetch()))
