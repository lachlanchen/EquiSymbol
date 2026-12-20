"""Question-only enrollment. Answer-bearing side tables are separate local files."""

from collections import Counter
from decimal import Decimal
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq
from equisymbol.visual_dialogue import ink, prompt
from research.parallel_reading import cases as old
from research.visual_dialogue import common as c
from research.visual_retention import selection as prior
from . import fetch
from .fetch import E, D as W

C = Path("research/print_reading")
SEED = 1200388
METHOD = "0ce9561d4ee7d2e2dcb4acd09bc57fae54d9cf463a6b466e4e8126414be82c5d"
PUBLISHERS = "b3329e249dfc9978b501bd7a07dc97b5391b01e978c8793001164c1211e51926"
PAIRED = "90a5a9c8d5b0942f73f1585b7002efba1c7b9aafd04378e985fa60d72ef462ad"
NUMBERS = ("en", "zh")
GROUPS = (*NUMBERS, "science")
OLD = ("arc", "mgsm", "ifeval")
TEST = "test"
FIT = "fit"
AGAIN = "retention"
NEW = (FIT, TEST)
SPLITS = (*NEW, AGAIN)
INSTRUCTIONS = {
    "en": "Show your calculation briefly. Put just the final number on the last line.",
    "zh": "请简要列出计算过程，最后一行只写最终数值。",
    "science": "Answer with the choice label alone.",
}
DECIMAL = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
BASE = c.HOME / "corpus" / "supervised"
EN = BASE / "arithmetic" / "main" / "train-00000-of-00001.parquet"
EN_HASH = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"
FINGERPRINTS = {
    str(BASE / "science" / p / "train-00000-of-00001.parquet"): h
    for p, h in (
        (
            "ARC-Easy",
            "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5",
        ),
        (
            "ARC-Challenge",
            "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
        ),
    )
}
FINGERPRINTS.update(
    {
        str(EN): EN_HASH,
        str(
            old.DATA / "train.ape.json"
        ): "a6dbbfca3d74b26a74207243a7a29db87f621a8f514b66e72185a495c514efd9",
    }
)


def number(text):
    raw = text.strip()
    if len(raw) < 96 and DECIMAL.fullmatch(raw):
        return Decimal(raw.replace(",", ""))
    return None


def ranked(split, group, ident):
    return c.digest(f"{SEED}/{split}/{group}/{ident}")


def question(ident, stem, body, group, answer, ordinal):
    return dict(
        id=ident,
        question=stem,
        text=body + "\n" + INSTRUCTIONS[group],
        group=group,
        answer=answer,
        ordinal=ordinal,
    )


def gsm(path):
    for i, obj in enumerate(pq.read_table(path, use_threads=False).to_pylist()):
        q = obj["question"]
        _, sep, gold = obj["answer"].rpartition("####")
        k = number(gold)
        good = sep and k is not None and 1 <= len(q) <= 1500
        yield question(str(i), q, q, "en", str(k) if good else None, i)


def candidates(group):
    path = fetch.location(group)
    if group == "en":
        yield from gsm(path)
    elif group == "zh":
        with path.open("rb") as stream:
            for i, line in enumerate(stream):
                obj = c.orjson.loads(line)
                q = obj["original_text"]
                ok = old.math_eligible(obj)
                yield question(str(i), q, q, "zh", ok[2][0] if ok else None, i)
    else:
        for i, obj in enumerate(pq.read_table(path, use_threads=False).to_pylist()):
            ok = old.choice_eligible(obj)
            yield question(
                str(obj["id"]),
                obj["question"],
                old.stem(obj),
                "science",
                ok[2][0] if ok else None,
                i,
            )


def teaching(group, trained):
    if group == "en":
        yield from gsm(EN)
        return
    for i, item in enumerate(trained):
        if (item["task"] == "number") != (group == "zh"):
            continue
        body = item["requests"][0].rsplit("\n", 1)[0]
        yield question(item["id"], item["question"], body, group, item["answers"][0], i)


def repeated(training):
    yield from training
    for row in pq.read_table(EN, columns=["question"], use_threads=False).to_pylist():
        yield row["question"]
    for path in FINGERPRINTS:
        if "science" in path:
            for row in pq.read_table(
                path, columns=["question"], use_threads=False
            ).to_pylist():
                yield row["question"]
    for row in old.read_fields("train.ape.json", ["original_text"]):
        yield row["original_text"]


def choose(rows, split, group, excluded, partial, budget):
    counts = Counter(total=len(rows))
    used = set()
    selected = []
    for r in sorted(rows, key=lambda r: ranked(split, group, r["id"])):
        key = old.clean(r["question"])
        q = r["text"]
        if not key or not r["answer"]:
            counts["eligibility"] += 1
        elif key in excluded:
            counts["previous"] += 1
        elif r["id"] in partial:
            counts["within_training"] += 1
        elif key in used:
            counts["duplicate"] += 1
        elif prompt.drawable(q) != q or not all(
            ink.supported(q, s) for s in (False, True)
        ):
            counts["glyph"] += 1
        else:
            used.add(key)
            if len(selected) >= budget:
                counts["unused"] += 1
                continue
            selected.append(r)
            counts["admitted"] += 1
    assert sum(counts.values()) == 2 * len(rows)
    if len(selected) < (budget if split == FIT else 128):
        raise ValueError((split, group, counts))
    return selected, dict(counts)


def screens():
    c.verify(FINGERPRINTS)
    fetch.restore()
    earlier, held, _ = old.load(PAIRED)
    extra, previous, train, history = old.references()
    assert len(train) == 32768 and len(history) > 0
    known = [*extra, *previous, *[x["question"] for x in held]]
    specs = {}
    for group in GROUPS:
        group_rows = list(candidates(group))
        specs[group] = group_rows
    # Never pick a teaching example identical to an evaluation/test stem.
    exclude = {old.clean(q) for q in known}
    excluded_fit = exclude | {
        old.clean(r["question"]) for grp in GROUPS for r in specs[grp]
    }
    counts = {FIT: {}, TEST: {}}
    selected = {FIT: [], TEST: []}
    for group in GROUPS:
        rows, kept = choose(
            list(teaching(group, earlier)), FIT, group, excluded_fit, set(), 192
        )
        selected[FIT].extend(rows)
        counts[FIT][group] = kept
        excluded_fit.update(old.clean(r["question"]) for r in rows)
    # Preserve only the normalized sets for the much larger training splits.
    historical = (
        [r["question"] for r in earlier]
        + known
        + [r["question"] for r in selected[FIT]]
    )
    past = set()
    templates = set()
    for stem in repeated(historical):
        past.add(old.clean(stem))
        templates.add(old.clean(stem, pattern=True))
    for group in GROUPS:
        subset = [r for r in specs[group] if r["answer"]]
        overlaps = {k for v in old.hits(subset, train) for k in v["identities"]}
        rows, kept = choose(specs[group], TEST, group, past, overlaps, 256)
        past.update(old.clean(r["question"]) for r in rows)
        for row in rows:
            row["template_overlap"] = (
                old.clean(row["question"], pattern=True) in templates
            )
        kept["selected_masked_overlap"] = sum(x["template_overlap"] for x in rows)
        selected[TEST].extend(rows)
        counts[TEST][group] = kept
    return selected, counts


def roster(pin, split):
    rec = c.read(E / "selection.json", pin)
    c.verify(rec["bindings"])
    return list(c.consume(W / (split + ".jsonl.gz"), rec["inputs"][split]))


def enroll(pin):
    timer = c.start()
    assert pin == METHOD
    out = E / "selection.json"
    if out.exists():
        raise FileExistsError(out)
    bindings = {
        **FINGERPRINTS,
        **c.common(),
        **c.pins(
            [
                C / "selection.py",
                C / "fetch.py",
                Path(old.__file__).relative_to(Path.cwd()),
            ]
        ),
        str(E / "publishers.json"): PUBLISHERS,
        str(E / "protocol.md"): fetch.RULE,
        str(E / "method.md"): pin,
        str(old.E / "selection.json"): PAIRED,
        str(c.E / "training.json"): old.TRAIN,
        str(c.E / "panel.json"): old.PANEL,
        str(prior.E / "sources.json"): old.REPEATED,
    }
    c.verify(bindings)
    selected, counts = screens()
    items, outputs, refs = [], {}, {}
    for split, rows in selected.items():
        inputs, keys = [], []
        for i, row in enumerate(rows):
            group = row["group"]
            identifier = row["id"]
            uid = f"{split}/{group}/{identifier}"
            keys.append(dict(id=uid, answer=row["answer"]))
            rank = ranked(split, group, identifier)
            obs = dict(
                id=uid,
                i=i,
                group=group,
                text=row["text"],
                limit=16 if group == "science" else 256,
                damage=1 + int(rank, 16) % 53,
            )
            inputs.append(obs)
            items.append(
                dict(
                    id=uid,
                    i=i,
                    rank=rank,
                    source=row["ordinal"],
                    stem=c.digest(row["question"]),
                    wording=c.digest(row["text"]),
                    masked=row.get("template_overlap"),
                    damage=obs["damage"],
                )
            )
        outputs[split] = c.rows(W / (split + ".jsonl.gz"), inputs)
        refs[split] = c.rows(W / (split + ".keys.jsonl.gz"), keys)
    earlier, figs = prior.restore(old.REPEATED)
    rem = [s for s in earlier if s["png"]]
    assert len(rem) == 1483
    assert (
        c.sha(figs)
        == c.read(prior.E / "sources.json", old.REPEATED)["files"][prior.FILES[1]]
    )
    outputs[AGAIN] = c.rows(
        W / (AGAIN + ".jsonl.gz"),
        [
            dict(
                id=r["id"],
                group=r["task"],
                text=r["text"],
                photo=r["png"],
                limit=r["limit"],
                i=j,
                ordinal=r["i"],
            )
            for j, r in enumerate(rem)
        ],
    )
    counts[AGAIN] = dict(Counter(s["task"] for s in rem))
    c.verify(bindings)
    print(
        "selected",
        counts,
        c.save(
            out,
            dict(
                bindings=bindings,
                inputs=outputs,
                keys=refs,
                items=items,
                counts=counts,
                elapsed=c.cost(timer),
            ),
        ),
    )


if __name__ == "__main__":
    enroll(*sys.argv[1:])
