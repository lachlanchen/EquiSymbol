"""Prepare DROP as printed passages and questions. No numeric answer inputs."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
import re
import sys

import numpy as np
from equisymbol import number_places as grammar
from equisymbol import window_reader as net
from research.reading_windows import build
from . import study as s
from .study import c

EPOCHS = 4
LABEL = -(10**17)
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
STUDY = ("train", "dev")


def corpus(split):
    assert split in STUDY
    with ZipFile(c.check(s.W / "drop.zip", s.SOURCE)) as z:
        doc = json.loads(z.read(f"drop_dataset/drop_dataset_{split}.json"))
    rows = sum(len(page["qa_pairs"]) for page in doc.values())
    assert rows == {"train": 77409, "dev": 9536}[split]
    return doc


def visible(text):
    return "".join(" " if x.isspace() else x for x in text)


def kinds(primary):
    if primary["number"].strip():
        return "number"
    if primary["spans"]:
        return "one_span" if len(primary["spans"]) == 1 else "multiple"
    return "date"


def target(primary):
    """Single gold or no supported production. All development rows are kept."""
    tag = kinds(primary)
    if tag == "number":
        n = grammar.reference(primary["number"])
        return tag, n if n is not None else LABEL, primary["number"].strip()
    if tag == "date":
        values = [primary["date"][k] for k in ("day", "month", "year")]
        return tag, LABEL, " ".join(v.strip() for v in values if v.strip())
    return tag, LABEL, (primary["spans"][0].strip() if tag == "one_span" else "")


def locate(line, answer):
    if not answer or len(answer) > net.INTERVAL:
        return []
    variants = [visible(answer)]
    pieces = variants[0].split()
    if len(pieces) > 1 and pieces[0].lower() in {"a", "the", "an"}:
        variants.append(" ".join(pieces[1:]))
    found = set()
    for fragment in variants:
        expr = (r"(?<!\w)" if fragment[0].isalnum() else "") + re.escape(fragment)
        if fragment[-1].isalnum():
            expr += r"(?!\w)"
        found.update(m.span() for m in re.finditer(expr, line, flags=re.I))
    return sorted(found)


def numerical(places, label):
    """The inventory for the label is a subset of the inference inventory."""
    if label == LABEL:
        return []
    return [
        grammar.NAMES[k]
        for k, (_, ys) in enumerate(grammar.actions([x.value for x in places]), 1)
        if (ys == label).any()
    ]


def rows(split):
    # At dev discard all annotations here, including the primary. They
    # are used only by the downstream scorer after the joint freeze.
    records = []
    outgoing = []
    distribution = Counter()
    accepted = Counter()
    sources = Counter()
    enabled = Counter()
    text_hash = sha256()
    page_hash = sha256()
    for key, doc in corpus(split).items():
        line = visible(doc["passage"])
        paragraph = line[: net.PAGE]
        assert paragraph
        parsed = list(grammar.scan(grammar.spelling(paragraph)))
        places = parsed[: grammar.MAXIMUM]
        sources["paragraph"] += 1
        sources["shortened_page"] += int(paragraph != line)
        sources["excess_places"] += int(len(parsed) > grammar.MAXIMUM)
        page_hash.update((key + "\0" + paragraph + "\0").encode())
        for index, row in enumerate(doc["qa_pairs"]):
            request = visible(row["question"])
            question = request[: net.QUESTION]
            assert question
            sources["questions"] += 1
            sources["shortened_question"] += int(request != question)
            text_hash.update(
                (key + "\0" + row["query_id"] + "\0" + question + "\0").encode()
            )
            sites = []
            label = LABEL
            if split == "train":
                tag, label, answer = target(row["answer"])
                distribution[tag] += 1
                if tag == "number":
                    # The quote option may only select a whole sequence of
                    # digits, never a trailing digit inside another numeral.
                    sites = [
                        (x.start, x.stop)
                        for x in parsed
                        if x.value == label
                        and paragraph[x.start].isascii()
                        and paragraph[x.start].isdigit()
                    ]
                else:
                    sites = locate(paragraph, answer)
                options = numerical(places, label)
                if not (sites or options):
                    continue
                accepted[tag] += 1
                enabled.update(options)
                enabled["quotation"] += int(bool(sites))
                enabled["quotation_only"] += int(bool(sites) and not options)
                enabled["computed_only"] += int(
                    not sites and not set(options).intersection({"read", "literal"})
                )
            records.append(
                dict(
                    id=row["query_id"],
                    key=key,
                    index=index,
                    passage=paragraph,
                    question=question,
                    language="en",
                    collection="DROP",
                    sites=sites,
                    absent=not sites,
                )
            )
            outgoing.append((places, label))
    assert len(set(x["id"] for x in records)) == len(records)
    return (
        records,
        outgoing,
        dict(
            original=dict(distribution),
            retained=dict(accepted),
            inventory=dict(sources),
            routes=dict(enabled),
            source=text_hash.hexdigest(),
            paragraphs=page_hash.hexdigest(),
        ),
    )


def address(length, q, places):
    plan = net.windows(length, q)
    starts = []
    for x in places:
        (k,) = [i for i, w in enumerate(plan) if w.first <= x.start < w.stop]
        w = plan[k]
        assert w.origin <= x.start < x.stop <= w.end
        starts.append((k, q + x.start - w.origin, q + x.stop - 1 - w.origin))
    return starts


def cells(records, annotations, ids, keys, folder):
    """Validate every digit against the physical shape alphabet used by the reader."""
    indices = [ids[ord(c)] for c in grammar.KNOWN]
    rank = [int(keys[i]) for i in indices]
    projection = grammar.Projection(rank)
    n = len(records)
    m = grammar.MAXIMUM
    view = np.full((n, m), -1, "i2")
    first = np.zeros((n, m), "i2")
    last = np.zeros((n, m), "i2")
    values = np.zeros((n, m), "i8")
    tags = np.zeros((n, m, grammar.ORDER_DIM), "f4")
    targets = np.empty(n, "i8")
    seen = set()
    for i, (record, (points, y)) in enumerate(zip(records, annotations, strict=True)):
        line = record["passage"]
        if record["key"] not in seen:
            visible_ids = np.frombuffer(
                line.translate(ids).encode("utf-16le", "surrogatepass"), "<u2"
            )
            pattern = projection(keys[visible_ids])
            assert len(pattern) == len(line)
            check = list(grammar.scan(pattern))[:m]
            if check != points:
                raise ValueError("Physical numeral scan and source positions disagree")
            seen.add(record["key"])
        look = address(len(line), len(record["question"]), points)
        size = len(points)
        for j, (k, a, b) in enumerate(look):
            view[i, j], first[i, j], last[i, j] = k, a, b
        v = [x.value for x in points]
        values[i, :size] = v
        tags[i, :size] = grammar.ranks(v)
        targets[i] = y
    np.savez(
        folder / "numerals.npz",
        view=view,
        first=first,
        last=last,
        values=values,
        tags=tags,
        targets=targets,
    )
    return dict(
        elements=int((view >= 0).sum()),
        no_numbers=int((view[:, 0] < 0).sum()),
        projection=rank,
        maximum=int((view >= 0).sum(1).max()),
        observed=int(len(seen)),
    )


def dependencies():
    return [
        s.R / "course.py",
        "research/reading_windows/build.py",
        "research/reading_windows/study.py",
        "research/reading_windows/reserve.py",
        "radial/stream_attention_transfer.py",
        "radial/stream_pointer_vision.py",
        "radial/ilm/paper.py",
        "research/visual_language/cache.py",
        "research/visual_evidence/project.py",
        "radial/stream_unlabelled_reader.py",
        "equisymbol/direct_reader.py",
    ]


def load_base():
    from equisymbol import direct_reader

    return direct_reader.read(s.INDEX, pin=s.ROOT)


def state(data, key):
    from equisymbol import direct_reader

    return direct_reader.location(data["parts"][key])


def prepare(split, folder):
    items, outgoing, counts = rows(split)
    print("sources", split, counts, flush=True)
    chars = set(grammar.KNOWN)
    for item in items:
        chars.update(item["question"])
        chars.update(item["passage"])
    models = load_base()
    ids, inv, lex, keys = build.table(chars, folder)
    # We use the old compiler only when its actual segmentation vocabulary
    # and camera table are the same as in the serving manifest.
    files, _ = build.dependency()
    assert c.sha(files["phrases"]) == c.sha(state(models, "phrases"))
    assert c.sha(build.cache.PATH) == c.sha(state(models, "table"))
    number_inventory = cells(items, outgoing, ids, keys, folder)
    lookup = build.geometry()
    np.save(folder / "geometry.npy", lookup, allow_pickle=False)
    compiled = build.encode(items, folder / "fields", ids, lex, keys, lookup)
    ledger = c.rows(
        folder / "inputs.gz",
        (
            {k: t[k] for k in ["key", "index", "id", "question", "passage"]}
            for t in items
        ),
    )
    return dict(
        coverage=counts,
        inventory=inv,
        compiled=compiled,
        numbers=number_inventory,
        source_rows=ledger,
    )


def main(plan):
    assert plan == s.PLAN
    clock, bind = s.begin("course", *dependencies())
    directory = s.W / "train"
    assert not directory.exists()
    with TemporaryDirectory(dir=s.W) as work:
        root = Path(work) / "train"
        root.mkdir()
        report = prepare("train", root)
        os.rename(root, directory)
    files = {
        str(p.relative_to(s.W)): c.sha(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }
    size = sum((s.W / k).stat().st_size for k in files)
    assert size < 4 << 30
    s.finish("course", clock, bind, files=files, size=size, verified=True, **report)


if __name__ == "__main__":
    main(*sys.argv[1:])
