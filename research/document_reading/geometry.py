"""Check training word locations independently of reading answers."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import tarfile
from . import training_words as w


def training_indices():
    pages = {}
    questions = {}
    for row in w.source():
        stem = row["ucsf_document_id"] + "_" + row["ucsf_document_page_no"]
        if (
            row["data_split"] != "train"
            or row["image"] != f"documents/{stem}.png"
            or not re.fullmatch("[A-Za-z0-9_-]+", stem)
        ):
            raise ValueError("Unexpected training identifier")
        key = row["questionId"]
        if key in questions or pages.setdefault(stem, row["docId"]) != row["docId"]:
            raise ValueError("Ambiguous training identity")
        questions[key] = row
    if len(set(pages.values())) != len(pages):
        raise ValueError("Training page aliases")
    return pages, questions


def annotated(members, archive):
    # Never extract a file from the archive to disk. A nontraining member cannot match.
    with tarfile.open(archive, "r|gz") as source:
        used = set()
        for m in source:
            if m.name not in members:
                continue
            if not m.isfile() or m.size > 8 << 20 or m.name in used:
                raise ValueError("Bad or repeated OCR record")
            used.add(m.name)
            with source.extractfile(m) as f:
                yield members[m.name], json.load(f)


def records():
    allowed, _ = training_indices()
    members = {k + ".json": v for k, v in allowed.items()}
    yield from annotated(members, w.get(w.OCR))


def texts():
    pages, q = training_indices()
    labels = defaultdict(list)
    for r in q.values():
        labels[r["docId"]].append(r)
    return labels


def page(item):
    results = item["recognitionResults"]
    if len(results) != 1:
        raise ValueError("Single-page geometry required")
    return results[0]


def words(item):
    for idx, line in enumerate(item["lines"]):
        for word in line["words"]:
            if len(word["boundingBox"]) != 8:
                raise ValueError("Expected four corners")
            yield idx, word["text"], word["boundingBox"]


def census():
    import numpy as np

    labels = texts()
    statuses = Counter()
    counts = Counter()
    columns = defaultdict(list)
    chars = Counter()
    seen = set()
    for idx, item in records():
        statuses[item["status"]] += 1
        seen.add(idx)
        x = page(item)
        columns["width"].append(x["width"])
        columns["height"].append(x["height"])
        columns["angle"].append(abs((x.get("clockwiseOrientation", 0) + 180) % 360 - 180))
        z = list(words(x))
        columns["tokens"].append(len(z))
        counts["words"] += len(z)
        raw = " ".join(t for _, t, _ in z)
        columns["chars"].append(len(raw))
        text = "".join(raw.lower().split())
        counts["pages"] += 1
        for q in labels[idx]:
            counts["questions"] += 1
            answers = q["answers"]
            counts["exact"] += int(any(t and t in raw for t in answers))
            counts["case"] += int(any(t and t.lower() in raw.lower() for t in answers))
            counts["joined"] += int(any(t and "".join(t.lower().split()) in text for t in answers))
        for _, word, coords in z:
            if word.isascii() and word.isprintable():
                counts["printable"] += 1
            chars.update(word)
        if z:
            pts = np.array([coords for _, _, coords in z]).reshape(-1, 4, 2)
            left = pts.min(axis=1)
            right = pts.max(axis=1)
            counts["outside"] += int(
                ((left < 0) | (right > [x["width"], x["height"]])).any(axis=1).sum()
            )
            counts["degenerate"] += int((left >= right).any(axis=1).sum())
            u, v = (right - left).T
            columns["word_width"].append(u)
            columns["word_height"].append(v)
            columns["aspect_percent"].append((100 * u / np.maximum(1, v)).astype("i"))
            columns["resized_height"].append(
                np.rint(v * 1024 / max(x["width"], x["height"])).astype("i")
            )
    counts["unmatched"] = len(labels.keys() - seen)
    counts["characters"] = sum(chars.values())
    counts["ascii"] = sum(v for k, v in chars.items() if k.isascii() and k.isprintable())
    probs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    return dict(
        counts=counts,
        statuses=statuses,
        percentile=probs,
        values={
            k: np.percentile(np.concatenate(seq) if isinstance(seq[0], np.ndarray) else seq, probs)
            .round(3)
            .tolist()
            for k, seq in columns.items()
        },
    )


def first_shard():
    import numpy as np
    import pyarrow.parquet as pq

    base = []
    pins = []
    fields = (
        "docId",
        "question",
        "ucsf_document_id",
        "ucsf_document_page_no",
        "questionId",
        "data_split",
    )
    audit = None
    for group in ("training", "boxes"):
        path, _, spec = next(w.a.entries(group))
        if not w.a.valid(path, spec):
            raise ValueError("Unverified format sample")
        pins.append(spec["sha256"])
        rows = (
            pq.ParquetFile(path)
            .read(columns=list(fields) + ["boxes", "words"], use_threads=False)
            .to_pylist()
        )
        if any(r["data_split"] != "train" for r in rows):
            raise ValueError("Not training")
        if group == "training":
            base = {int(r["questionId"]): r for r in rows}
            continue
        if any(
            any(str(base[int(row["questionId"])][k]) != str(row[k]) for k in fields)
            or len(row["words"]) != len(row["boxes"])
            for row in rows
        ):
            raise ValueError("Unmatched weak annotations")
        corners = np.asarray([box for r in rows for box in r["boxes"]])
        sides = corners[:, 2:] - corners[:, :2]
        audit = dict(
            rows=len(rows),
            pages=len({r["docId"] for r in rows}),
            matches=len(rows),
            boxes=len(sides),
            minimum=sides.min(0).tolist(),
            maximum=sides.max(0).tolist(),
            files=pins,
        )
    return audit


def run():
    from time import perf_counter

    start = perf_counter()
    out = w.a.PUBLIC / "geometry.json"
    if out.exists():
        raise FileExistsError(out)
    report = {
        "format": "training-geometry/1",
        "protocol": w.PROTOCOL,
        "amendment": w.RULE,
        "archives": w.FILES,
        "code": {
            k: w.a.checksum(Path(__file__).with_name(k))
            for k in ("training_words.py", "geometry.py", "archives.py")
        },
        "format_sample": first_shard(),
        "annotations": census(),
    }
    report["seconds"] = round(perf_counter() - start, 4)
    with out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(out, w.a.checksum(out), report["annotations"]["counts"])


if __name__ == "__main__":
    run()
