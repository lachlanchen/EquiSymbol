"""Select ChartQA training lessons and bind ordinary printed and typed requests.

The validation readers in this module never request an answer column. File
identities cover the original archives used later for the closed comparison.
"""

from collections import Counter
import json
import sys
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from equisymbol.visual_dialogue import (
    ink,
    lesson,
    lesson_data,
    prompt,
    reading,
    shared_reader,
)
from research.ink_prediction import sources, study as original
from research.visual_dialogue import common as c, corpus
from . import study as s

TRAIN = s.W / "input" / "collection.jsonl"
EVAL = s.W / "input" / "inputs.jsonl.gz"
EXTRA = "\nGive a short answer."
STAGE = "sources"


def fields(split):
    if split not in ("train", "val"):
        raise ValueError("Wrong chart split")
    return ["query", "image", "human_or_machine"] + (
        ["label"] if split == "train" else []
    )


def chart_rows(split):
    columns = fields(split)
    total = 0
    for path in s.shards(split):
        file = pq.ParquetFile(path)
        origin = c.orjson.loads(file.schema_arrow.metadata[b"huggingface"])
        if origin["info"]["features"]["human_or_machine"]["names"] != [
            "human",
            "machine",
        ]:
            raise ValueError("Unexpected question source codes")
        offset = 0
        for batch in file.iter_batches(
            batch_size=32, columns=columns, use_threads=False
        ):
            assert batch.schema.names == columns
            for i, x in enumerate(batch.to_pylist(), offset):
                human = x["human_or_machine"] == 0
                if human:
                    total += 1
                if split == "train" and not human:
                    continue
                q = x["query"]
                data = x["image"]["bytes"]
                assert isinstance(q, str) and q.strip() and data
                key = dict(
                    shard=path.name,
                    row=i,
                    source=c.digest(data),
                    rgb=ink.visual_hash(ink.photo(data)),
                    identity=c.identity(q),
                    question=q,
                )
                yield key, data, human, x["label"] if split == "train" else None
            offset += len(batch)
        assert offset == file.metadata.num_rows
    assert total == {"train": 7398, "val": s.VAL}[split]


def editorial(q):
    return c.identity(q.removesuffix(EXTRA).removesuffix(shared_reader.SUFFIX))


def previous():
    # Recover both exact training prompts and the earlier bare chart questions.
    old, _ = sources.fit_check()
    key = old["normalized"].copy()
    for r in corpus.training(original.TRAIN):
        key.add(editorial(r["question"]))
        if r["task"] == "charts":
            assert r["question"].endswith(EXTRA)
            key.add(c.identity(r["question"][: -len(EXTRA)]))
    other = {editorial(x["question"]) for x in c.roster(original.CASES)}
    return {"fit": (old["images"], key), "replayed": (old["older_images"], other)}


def render(tokenizer, q):
    whole = q + shared_reader.SUFFIX
    lesson.encode(tokenizer, whole)
    item = reading.take(whole)
    if item.lexical(tokenizer) != whole or reading.take(q).lexical(tokenizer) != q:
        raise ValueError("The pictured and typed requests do not correspond")
    return ink.visual_hash(item.picture())


def store(folder, data):
    name = c.digest(data)
    path = folder / name
    if path.exists():
        c.check(path, name)
    else:
        path.write_bytes(data)
    return name


def scenes(folder, tokenizer):
    keep = []
    seen = set()
    with sources.Transfer(s.PRIOR) as old:
        for j, row in enumerate(sources.source_rows()):
            info = old.turns[j]
            if info["rgb"] in seen:
                continue
            q = row["question"]
            raw = row["image"]["bytes"]
            assert (
                info["id"] == row["question_id"]
                and c.digest(q) == info["question"]
                and info["source"] == c.digest(raw)
            )
            # As in the original edition, retain the first image of a two-image MPO.
            actual = sources.decode(raw)
            assert ink.visual_hash(actual) == info["rgb"]
            from radial.stream_folio import png

            payload = png(actual)
            assert ink.visual_hash(ink.photo(payload)) == info["rgb"]
            print_hash = render(tokenizer, q)
            assert print_hash == info["printed"]
            keep.append(
                dict(
                    task="scene",
                    index=len(keep),
                    row=j,
                    id=info["id"],
                    rgb=info["rgb"],
                    question=q,
                    identity=c.identity(q),
                    printed=print_hash,
                    file=store(folder, payload),
                    source=info["source"],
                )
            )
            seen.add(info["rgb"])
            if len(keep) == s.RECHECK:
                break
    assert len(keep) == s.RECHECK
    return keep


def exposures(item, prior):
    found = {}
    for name, (images, qs) in prior.items():
        found[name + "_image"] = item["rgb"] in images
        found[name + "_question"] = item["identity"] in qs
    return found


def exchange(values):
    for j, x in enumerate(values):
        x["donor"] = next(
            (
                k % len(values)
                for k in range(j + 1, j + len(values))
                if values[k % len(values)]["rgb"] != x["rgb"]
            ),
            None,
        )
        if x["donor"] is None:
            raise ValueError("No different chart")


def charts(folder, tokenizer, prior):
    keep = []
    images = set()
    questions = set()
    for row, data, human, _ in chart_rows("val"):
        images.add(row["rgb"])
        questions.add(row["identity"])
        if not human:
            continue
        overlap = exposures(row, prior)
        keep.append(
            dict(
                **row,
                task="chart",
                index=len(keep),
                printed=render(tokenizer, row["question"]),
                file=store(folder, data),
                overlap=overlap,
                clean=not any(overlap.values()),
            )
        )
    assert len(keep) == s.VAL
    exchange(keep)
    return keep, (images, questions)


def rank(item):
    return c.digest(
        f'{s.SEED}/{item["source"]}/{c.digest(item["question"])}/{item["shard"]}/{item["row"]}'
    )


def eligibility(key, refs, blocked, tokenizer):
    if any(exposures(key, blocked).values()):
        return "overlap"
    if not refs or not isinstance(refs[0], str) or not refs[0].strip():
        return "empty"
    answer = refs[0]
    if not ink.supported(prompt.drawable(key["question"] + shared_reader.SUFFIX)):
        return "print"
    try:
        lesson.encode(tokenizer, key["question"] + shared_reader.SUFFIX)
        lesson.target(tokenizer, answer)
    except ValueError:
        return "unsupported"
    return "eligible"


def fit(folder, tokenizer, blocked):
    candidates = {}
    counts = Counter()
    for row, _, _, refs in chart_rows("train"):
        status = eligibility(row, refs, blocked, tokenizer)
        counts[status] += 1
        if status != "eligible":
            continue
        item = dict(**row, rank=rank(row), answer=refs[0])
        key = item["rgb"]
        if key not in candidates or item["rank"] < candidates[key]["rank"]:
            candidates[key] = item
    ordered = sorted(candidates.values(), key=lambda x: x["rank"])
    chosen = ordered[: min(len(ordered) // 16 * 16, s.COUNT)]
    assert len(chosen) >= 1024
    needed = {(r["shard"], r["row"]): r for r in chosen}
    # Save only the selected primary files, in the same local format a user supplies.
    for x, data, _, refs in chart_rows("train"):
        rec = needed.pop((x["shard"], x["row"]), None)
        if rec is None:
            continue
        assert x["rgb"] == rec["rgb"] and rec["answer"] == refs[0]
        assert rec["source"] == store(folder, data)
    assert not needed
    with (folder / TRAIN.name).open("x", encoding="utf8") as dest:
        for x in chosen:
            x["printed"] = render(tokenizer, x["question"])
            dest.write(
                json.dumps(
                    dict(
                        question=x["question"],
                        page=x["source"],
                        phrase=True,
                        answer=x["answer"],
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    src = lesson_data.Source(folder / TRAIN.name)
    assert len(src) == len(chosen)
    return chosen, dict(
        eligibility=counts,
        images=len(candidates),
        examples=len(src),
        collection=src.identity,
    )


def read(pin):
    info = s.read(STAGE, pin)
    assert info["cases"] == s.ALL
    records = list(c.consume(EVAL, info["ledger"]))
    columns = {t: [x for x in records if x["task"] == t] for t in s.CASES}
    for task, items in columns.items():
        assert len(items) == {"chart": s.VAL, "scene": s.RECHECK}[task]
        assert [x["index"] for x in items] == list(range(len(items)))
        if task == "chart":
            check = [{k: v for k, v in x.items() if k != "donor"} for x in items]
            exchange(check)
            assert items == check
        for x in items:
            if "answer" in x or "label" in x:
                raise ValueError("Answer in source table")
    return info, columns


def picture(row):
    return c.check(EVAL.parent / row["file"], row["file"]).read_bytes()


def main(plan, pin):
    tic = s.enter(STAGE)
    assert plan == s.PROTOCOL and pin == s.PRIOR
    bound = s.bind(
        s.ASSETS,
        s.R / "prepare.py",
        *s.LEARN,
        s.APP,
        *s.checkout(),
        original.path("sources"),
        original.R / "sources.py",
        c.R / "corpus.py",
    )
    s.W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if EVAL.parent.exists():
        raise FileExistsError(EVAL.parent)
    proc, _ = sources.processor()
    tok = proc.tokenizer
    priors = previous()
    print("old inputs authenticated", flush=True)
    with TemporaryDirectory(dir=s.W) as temp:
        folder = c.Path(temp) / "input"
        folder.mkdir(mode=0o700)
        retention = scenes(folder, tok)
        priors["scenes"] = (
            {x["rgb"] for x in retention},
            {x["identity"] for x in retention},
        )
        val, reject = charts(folder, tok, priors)
        print("projected", len(val), len(retention), flush=True)
        blocked = {"validation": reject, **priors}
        selected, summary = fit(folder, tok, blocked)
        assert len({x["rgb"] for x in selected}) == len(selected)
        assert all(not any(exposures(x, blocked).values()) for x in selected)
        choice = c.rows(folder / "training.jsonl.gz", selected)
        ledger = c.rows(folder / EVAL.name, val + retention)
        counts = dict(
            rows=len(val),
            charts=len({x["rgb"] for x in val}),
            clean=sum(x["clean"] for x in val),
            clean_charts=len({x["rgb"] for x in val if x["clean"]}),
            overlaps={k: sum(x["overlap"][k] for x in val) for k in val[0]["overlap"]},
            photos=len(retention),
            distinct_source_files=len({x["source"] for x in retention}),
        )
        folder.rename(EVAL.parent)
    s.publish(
        STAGE,
        tic,
        bound,
        edition=c.read(s.ASSETS, s.EDITION)["chart"]["revision"],
        cases=s.ALL,
        selection=choice,
        collection=c.sha(TRAIN),
        ledger=ledger,
        evaluation=counts,
        training=summary,
        prior=pin,
        seed=s.SEED,
        training_conflicts=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
