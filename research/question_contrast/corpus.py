"""Enumerate pages and questions without consulting test reference fields."""

import ast
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import struct

from PIL import Image
import pyarrow.parquet as pq

from research.visual_dialogue import common as c
from . import fetch, study as s

PREFIX = "contrast/469/question/"


def image(data):
    with Image.open(BytesIO(data)) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Expected one image")
        return source.convert("RGB")


def identity(img):
    h = hashlib.sha256(struct.pack(">II", *img.size))
    h.update(img.convert("RGB").tobytes())
    return h.hexdigest()


def leaves(raw):
    # The publisher serialises Python literals in a UTF-8 column.
    # Accept only list and dictionary nodes and omit answer value
    # access in the test source view.
    if not isinstance(raw, str) or not 0 < len(raw) <= 2**20:
        raise ValueError("Invalid pair payload")
    rows = ast.parse(raw.strip(), mode="eval").body
    if not isinstance(rows, ast.List):
        raise ValueError("Pair list required")
    for r in rows.elts:
        if not isinstance(r, ast.Dict):
            raise ValueError("Question mapping required")
        fields = {}
        for k, v in zip(r.keys, r.values, strict=True):
            if (
                not isinstance(k, ast.Constant)
                or not isinstance(k.value, str)
                or k.value in fields
            ):
                raise ValueError("Invalid field")
            fields[k.value] = v
        yield fields


def cases(raw, train):
    result = []
    for n, fields in enumerate(leaves(raw)):
        question = ast.literal_eval(fields["question"])
        if not isinstance(question, str):
            raise ValueError("Need a literal question")
        q = dict(n=n, q=question, sha=c.digest(question))
        if train:
            answer = ast.literal_eval(fields["answer"])
            if isinstance(answer, str):
                answer = [answer]
            if not isinstance(answer, list) or not all(
                isinstance(a, str) for a in answer
            ):
                raise ValueError("Training label shape")
            q["answer"] = next((v for v in answer if v.strip()), None)
        result.append(q)
    return result


def first(questions):
    seen = set()
    out = []
    for q in sorted(questions, key=lambda a: c.digest(PREFIX + a["q"])):
        if q["q"].strip() and q["q"] not in seen:
            seen.add(q["q"])
            out.append(q)
            if len(out) == 2:
                break
    return out


def photos(split, *, rows=None):
    if split not in ("train", "test"):
        raise ValueError(split)
    for name in sorted(fetch.FILES):
        if not name.startswith(split + "-"):
            continue
        stream = pq.ParquetFile(s.ORIGINALS / name)
        if stream.schema_arrow.names != ["image", "id", "qa_pairs", "lang"]:
            raise ValueError("Unexpected release")
        offset = 0
        for batch in stream.iter_batches(batch_size=8, use_threads=False):
            if rows is None or any(
                (name, offset + n) in rows for n in range(batch.num_rows)
            ):
                for i, entry in enumerate(batch.to_pylist()):
                    if rows is not None and (name, offset + i) not in rows:
                        continue
                    buf = entry["image"]["bytes"]
                    yield (name, offset + i), entry, buf, image(buf)
            offset += batch.num_rows
        if offset != stream.metadata.num_rows:
            raise ValueError("Incomplete data")


def manifest(split):
    out = []
    for i, ((name, n), item, blob, img) in enumerate(photos(split)):
        lang = item["lang"]
        if lang not in s.LANG or not isinstance(item["id"], str):
            raise ValueError("Unrecognised page")
        qq = cases(item["qa_pairs"], split == "train")
        rgb = identity(img)
        page = dict(
            i=i,
            lang=lang,
            name=name,
            row=n,
            publisher=item["id"],
            source=rgb,
            original=c.digest(blob),
            size=img.size,
            questions=qq,
        )
        for q in qq:
            q["key"] = f'{i}/{q["n"]}'
            q["page"] = i
        out.append(page)
        if (i + 1) % 1024 == 0:
            print("catalogued", split, i + 1, flush=True)
    if len(out) != {"train": 6678, "test": 2116}[split]:
        raise ValueError("Release size")
    return out


def census(pages):
    groups = defaultdict(set)
    for p in pages:
        groups[p["source"]].add(p["lang"])
    return dict(
        pages=len(pages),
        photos=len(groups),
        cross_language_images=sum(len(v) > 1 for v in groups.values()),
        files=len({p["original"] for p in pages}),
        page_ids=len({(p["lang"], p["publisher"]) for p in pages}),
        languages=Counter(p["lang"] for p in pages),
        questions=sum(len(p["questions"]) for p in pages),
        by_language={
            lang: sum(len(p["questions"]) for p in pages if p["lang"] == lang)
            for lang in s.LANG
        },
        distinct_questions=len({q["q"] for p in pages for q in p["questions"]}),
        blank_questions=sum(not q["q"].strip() for p in pages for q in p["questions"]),
    )


def links(fit, test):
    out = {}
    for tag in ("source", "original"):
        x, y = ({p[tag] for p in data} for data in (fit, test))
        out[tag] = len(x & y)
    qs = {q["q"] for p in fit for q in p["questions"]}
    matching = [q["q"] for p in test for q in p["questions"] if q["q"] in qs]
    return out | dict(
        question_types=len(set(matching)), question_occurrences=len(matching)
    )


def evaluation(pages):
    """Map each additional request to its original source ordinal and donor."""
    grouped = defaultdict(list)
    for p in pages:
        grouped[p["lang"], p["source"]].append(p)
    decisions = {}
    for lang in s.LANG:
        ids = sorted(src for language, src in grouped if language == lang)
        selected = ids[: s.EXTRA]
        if len(selected) < 2:
            raise ValueError("Need at least two pictures per language")
        for rank, src in enumerate(ids):
            donor = None
            if rank < len(selected):
                code = selected[(rank + 1) % len(selected)]
                donor = grouped[lang, code][0]["i"]
            choices = first([q for p in grouped[lang, src] for q in p["questions"]])
            for j, q in enumerate(choices):
                assert q["key"] not in decisions
                decisions[q["key"]] = dict(
                    rank=rank, first=j, paired=len(choices) == 2, donor=donor
                )
    return decisions


def eligible(train, test):
    """Protect every decoded test photograph, across languages as well."""
    barrier = {p["source"] for p in test}
    source = set()
    rows = []
    count = Counter()
    for p in train:
        if p["source"] in barrier:
            count["also_test"] += 1
        elif p["source"] in source:
            count["repeated_image"] += 1
        else:
            source.add(p["source"])
            item = dict(p)
            item["questions"] = first(p["questions"])
            if not item["questions"]:
                count["no_question"] += 1
            else:
                rows.append(item)
    return rows, count


def alternate(records, limit):
    pools = {lang: [] for lang in s.LANG}
    for p in records:
        pools[p["lang"]].append(p)
    order = []
    for lang in pools:
        pools[lang].sort(key=lambda r: r["source"], reverse=True)
    while len(order) < limit and any(pools.values()):
        for pool in pools.values():
            if pool:
                order.append(pool.pop())
                if len(order) == limit:
                    break
    return order
