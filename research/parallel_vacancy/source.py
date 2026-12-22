"""Align licensed training questions. No held answers enter this module."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
import pyarrow.parquet as pq

from research.visual_calibration import fit as former
from research.visual_calibration.fit import c, load_rows, sha, write
from research.visual_reading import requests as earlier

HERE = Path("research/parallel_vacancy")
OUT = Path("evidence/stream-v1/parallel-vacancy")
HOME = Path.home() / ".cache/equisymbol/parallel-vacancy"
BANK = HOME / "bank"
PLAN = "92c4ea65e907f2dd31083895fc22fd9837eb64d145690e03632b090918d34e00"
PUBLISHER = "https://huggingface.co/datasets/real-jiakai/chinese-squadv2/resolve/5ba5df5f19fe63b5a779a17494b51d6a92c4f54b"
TRAIN = "c575af699c291d3dedd57b41f349836389d31f6869c47e72040f9a8f8fdae9b7"
CARD = "51dbce1e3874bc6125605e3d6865d4e8cd92e8432d763130ef74c08ceb424b8e"
TRAIN_NAME = "data/train-00000-of-00001.parquet"
RECOUNT = "27feafc2422306a0c8e98f0e61c16f9034b9a4c78478a9e7fbe9e5c36f136e0c"


def material():
    c.PIN(HOME / "train.parquet", TRAIN)
    c.PIN(HOME / "original.md", CARD)
    c.PIN(OUT / "protocol.md", PLAN)
    c.PIN(Path("evidence/stream-v1/unbound-ink/recount.json"), RECOUNT)
    stock = former.source()
    c.base.dataset(c.COURSE)
    return dict(
        source=former.PRIOR,
        code=c.ENGINE(
            HERE / "source.py",
            HERE / "__init__.py",
            "research/visual_support/course.py",
            "research/visual_evidence/project.py",
            "research/visual_evidence/sources.py",
            "research/visual_calibration/fit.py",
            "research/quote_or_silence/source.py",
            "research/stream_held.py",
            "research/visual_reading/requests.py",
            "tests/test_parallel_vacancy_source.py",
        ),
        prior=RECOUNT,
        protocol=PLAN,
        course=c.COURSE,
        alignment=TRAIN,
        documentation=CARD,
        transfer=stock["files"]["transfer.gz"],
        earlier=earlier.SOURCE,
        table=c.project.TABLE,
        language="paired English and Chinese",
        release=PUBLISHER,
        member=TRAIN_NAME,
    )


def stamp(s):
    return sha256(c.sources.norm(s).encode()).digest()


def avoid(bind):
    groups = defaultdict(set)
    src = c.read(c.sources.OUT)
    for section, rows in [
        ("validation", c.project.rows("calibration", src)),
        ("dev", c.pictures.inputs(src)),
        ("transfer", load_rows(c.PRIVATE / "transfer.gz", bind["transfer"])),
    ]:
        for r in rows:
            for field in ("passage", "question"):
                groups[section + "_" + field].add(stamp(r[field]))
    for r in earlier.r.inputs(earlier.SOURCE):
        groups["retention_passage"].add(stamp(r["passage"]))
        groups["retention_question"].update(stamp(q) for q in r["questions"])
    code = c.read(c.base.paths.POPULATION)["private"]["rows.jsonl.gz"]
    for r in load_rows(c.base.paths.COURSE / "rows.jsonl.gz", code):
        groups["previous_question"].add(stamp(r["question"]))
    return groups


def align(english, v, screen):
    if (
        v["id"] != english["publisher_id"]
        or v["context_en"] != english["passage"]
        or v["question_en"] != english["question"]
    ):
        return None, "source"
    if v["is_impossible"] != english["absent"]:
        return None, "label"
    p, q = v["context"], v["question"]
    if not c.sources.norm(p) or not c.sources.norm(q):
        return None, "empty"
    if len(p) + len(q) > c.sources.LIMIT:
        return None, "length"
    if p == q or (p, q) == (v["context_en"], v["question_en"]):
        return None, "unchanged"
    for key, value in [("passage", p), ("question", q)]:
        fp = stamp(value)
        if any(
            what.endswith("_" + key) and fp in records
            for what, records in screen.items()
        ):
            return None, "blocked_" + key
    a = v["answers"]
    if len(a["text"]) != len(a["answer_start"]) or len(a["text"]) != int(
        not v["is_impossible"]
    ):
        return None, "number"
    record = dict(
        is_impossible=v["is_impossible"],
        answers=[
            dict(text=s, answer_start=i)
            for s, i in zip(a["text"], a["answer_start"], strict=True)
        ],
    )
    sites, label = c.sources.intervals(p, record)
    if label != ("absent" if english["absent"] else "present"):
        return None, "site_" + label
    return dict(english, language="zh", passage=p, question=q, sites=sites), "added"


def gather(bind):
    screen = avoid(bind)
    status, *_ = c.lesson_rows()
    selected = []
    english = {}
    for j, r in enumerate(c.project.rows("train", c.read(c.sources.OUT))):
        if status[j, 2]:
            continue
        assert len(c.project.sites(r)) == 1
        if r["language"] == "en":
            key = r["publisher_id"]
            assert key not in english
            english[key] = len(selected)
        selected.append(r)
    assert len(english) == 43934 and len(selected) == 46401
    print("screened", len(selected), flush=True)
    seen = set()
    matched = {}
    count = Counter()
    origins = Counter()
    publisher = pq.ParquetFile(HOME / "train.parquet")
    for block in publisher.iter_batches(batch_size=1024, use_threads=False):
        for r in block.to_pylist():
            pid = r["id"]
            if pid not in english:
                continue
            if pid in seen:
                raise ValueError("Duplicated training ID")
            seen.add(pid)
            i = english[pid]
            x, reason = align(selected[i], r, screen)
            count[reason] += 1
            if x is not None:
                origins[r["translation_source"]] += 1
                matched[i] = x
    count["missing"] = len(english) - len(seen)
    assert sum(count.values()) == len(english) and len(matched) == count["added"]
    return (
        selected,
        matched,
        dict(
            screen={k: len(v) for k, v in screen.items()},
            translations=dict(count),
            edition=dict(origins),
            publisher=publisher.metadata.num_rows,
        ),
    )


def key(s):
    return sha256(("match/v1/" + s).encode()).hexdigest()


def grouping(natural, parallel):
    blocks = defaultdict(lambda: [[], []])
    page = defaultdict(set)
    for i, x in parallel.items():
        a = natural[i]
        assert a["publisher_id"] == x["publisher_id"] and a["absent"] == x["absent"]
        blocks[a["passage"], x["passage"]][int(a["absent"])].append(i)
        page[a["passage"]].add(x["passage"])
    both = []
    paired = set()
    texts = set()

    def rank(i):
        return key(natural[i]["publisher_id"])

    for (p, z), classes in blocks.items():
        pos, neg = (sorted(candidates, key=rank) for candidates in classes)
        for j, k in zip(pos, neg):
            if (
                natural[j]["question"] == natural[k]["question"]
                or parallel[j]["question"] == parallel[k]["question"]
            ):
                continue
            assert j not in paired and k not in paired
            both.append((j, k))
            paired.update([j, k])
            texts.add(p)
    order = sorted(parallel)
    mirror = np.full(len(natural), -1, dtype="<i4")
    mirror[order] = len(natural) + np.arange(len(order))
    pairs = np.array(sorted(both), dtype="<i4").reshape(-1, 2)
    assignments = np.column_stack((pairs, mirror[pairs]))
    report = dict(
        paragraphs=len(page),
        variants=sum(map(len, page.values())),
        split=sum(len(v) > 1 for v in page.values()),
        compatible=len(blocks),
        paired_pages=len(texts),
        pairs=len(pairs),
        paired_images=4 * len(pairs),
        qualified=len(texts) >= 1000,
    )
    return natural + [parallel[i] for i in order], assignments, report


def render(folder, rows):
    p = c.project
    chars = {x for r in rows for k in ("question", "passage") for x in r[k]}
    original = p.cache.audit(p.TABLE)
    encoder, inventory = p.optical(chars, original, folder)
    desc = p.encode(folder / "train", rows, encoder)
    assert desc["rows"] == desc["labels"] == len(rows)
    vocab = p.BookInput("trained").symbols.alphabet.spelling
    names = [sha256(vocab.cell(x).rgba).hexdigest() for x in sorted(chars)]
    item = c.read(c.DEEP)["files"]["phrases"]
    index = c.DEEP.parent / item["path"]
    c.PIN(index, item["sha256"])
    registered = {h: i + 1 for i, h in enumerate(c.read(index)["hashes"])}
    address = np.asarray([0] + [registered.get(h, 0) for h in names], "<u2")
    address.tofile(folder / "visual")
    keys = np.memmap(folder / "train/keys", "<u2", "r")
    assert len(keys) == desc["positions"] and (len(names) == len(set(names)))
    # Reconstruct every physical row and boundary without trusting stream order.
    at = 0
    mask = 0
    for chunk in range(0, len(rows), 2048):
        text = "".join(r["question"] + r["passage"] for r in rows[chunk : chunk + 2048])
        actual = keys[at : at + len(text)]
        assert actual.tobytes() == text.translate(encoder).encode(
            "utf-16le", "surrogatepass"
        )
        mask += np.count_nonzero(address[actual] == 0)
        at += len(text)
    assert at == len(keys)
    return dict(
        **desc,
        inventory=inventory,
        lookup=item["sha256"],
        unknown_marks=int(mask),
        unknown_types=int((address[1:] == 0).sum()),
    )


FILES = (
    "visual",
    "pairs",
    "bank.npy",
    *("train/" + n for n in ("keys", "layout", "index", "sites")),
)


def release(pin):
    record = c.admit(OUT / "source.json", pin)
    assert record["bindings"] == material() and record["groups"]["qualified"]
    assert record["files"] == {k: sha(BANK / k) for k in FILES}
    return record


def main(plan, source, earlier_pin):
    t = perf_counter()
    cg = c.bounds(16, False)
    if (
        (plan, source, earlier_pin) != (PLAN, former.PRIOR, RECOUNT)
        or BANK.exists()
        or (OUT / "source.json").exists()
    ):
        raise ValueError("Check source pins and private destination")
    bind = material()
    originals, parallel, stats = gather(bind)
    rows, pairs, report = grouping(originals, parallel)
    print("paired", report, stats, flush=True)
    census = Counter(
        ("parallel" if i >= len(originals) else row["language"])
        + ("_absent" if row["absent"] else "_present")
        for i, row in enumerate(rows)
    )
    with TemporaryDirectory(dir=HOME) as staging:
        dst = Path(staging) / "bank"
        dst.mkdir()
        pairs.tofile(dst / "pairs")
        extra = render(dst, rows)
        hashes = {k: sha(dst / k) for k in FILES}
        assert material() == bind
        dst.rename(BANK)
    cost = c.receipt(cg, t)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 7200
    write(
        OUT / "source.json",
        dict(
            stage="source",
            bindings=bind,
            files=hashes,
            cost=cost,
            groups=report,
            census=dict(census),
            natural=len(originals),
            projection=extra,
            **stats,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
