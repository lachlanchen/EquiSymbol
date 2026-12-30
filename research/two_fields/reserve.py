"""Group questions by the physical page without reading any answer."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import gzip
import json
import os

P = Path("evidence/stream-v1")
W = Path(".local/stream-v1")
SOURCE = "document-reading"
OTHER = "one-field"
D = P / "two-fields"
SELECTION = D / "sources.json"
ROSTER = "2730d05fb3362aaf765c6f0a2dfdc7b7263df7b9a3536f867678ebb3c16c7b10"
PROTOCOL = "f98e35bb27fc9c6c616d3381903ad56790292eb7f5fd195b27e2fd3461aafeff"
STRATA = ("clean", "exposed")


def digest(p):
    h = sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def confirmed(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError(f"File has changed: {path}")
    return path


def read(path, expected):
    return json.loads(confirmed(path, expected).read_bytes())


def lines(path, expected):
    with gzip.open(confirmed(path, expected), "rb") as f:
        for row in f:
            yield json.loads(row)


def write(path, data):
    encoded = (
        json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    with path.open("xb") as dst:
        dst.write(encoded)
        dst.flush()
        os.fsync(dst.fileno())
    print("terminal", digest(path), flush=True)


def normal(text):
    return " ".join(text.lower().split())


def pair_key(i, j):
    return sha256(f"two-fields/v1/{i}/{j}".encode()).digest(), i, j


def sample(rows):
    docs = {}
    exposure = set()
    for i, x in enumerate(rows):
        if x["index"] != i:
            raise ValueError("Nonsequential roster")
        doc = x["document"]
        if any(x["exposure"][k] for k in ("document", "encoded", "pixels")):
            exposure.add(doc)
        docs.setdefault(doc, defaultdict(list))[x["page"]].append(i)
    pairs = {k: [] for k in STRATA}
    count = {k: Counter() for k in STRATA}
    for doc, by_page in docs.items():
        k = "exposed" if doc in exposure else "clean"
        c = count[k]
        c["documents"] += 1
        best = None
        for seq in by_page.values():
            c["pages"] += 1
            c["questions"] += len(seq)
            if any(rows[i]["clean"] != (k == "clean") for i in seq):
                raise ValueError("Inconsistent exposure flags")
            if len({rows[i]["pixels"] for i in seq}) != 1:
                raise ValueError("Conflicting page views")
            used = False
            for i, j in combinations(seq, 2):
                left, right = rows[i], rows[j]
                if left["query"] == right["query"] or normal(
                    left["question"]
                ) == normal(right["question"]):
                    c["question_duplicates"] += 1
                    continue
                c["candidates"] += 1
                used = True
                key = pair_key(i, j)
                if best is None or key < best:
                    best = key
            c["paired_pages"] += int(used)
        if best is not None:
            pairs[k].append(best[1:])
    meta = {}
    for k in pairs:
        b = json.dumps(pairs[k], separators=(",", ":")).encode("ascii")
        meta[k] = dict(**count[k], selected=len(pairs[k]), sha256=sha256(b).hexdigest())
    return pairs, meta


def selection():
    confirmed(D / "protocol.md", PROTOCOL)
    info = read(P / SOURCE / "reservation.json", ROSTER)
    rows = list(lines(W / SOURCE / "originals.jsonl.gz", info["source"]))
    if (
        not info["complete"]
        or len(rows) != 5349
        or len(set(x["id"] for x in rows)) != 5349
    ):
        raise ValueError("Incomplete validation source")
    if any("answers" in x for x in rows):
        raise ValueError("Labels found in source projection")
    pairs, counts = sample(rows)
    if counts["clean"]["questions"] != 1897 or counts["clean"]["documents"] != 415:
        raise ValueError("Incomplete clean sample")
    return (
        rows,
        pairs,
        dict(
            protocol=PROTOCOL,
            source=ROSTER,
            ledger=info["source"],
            code=digest(Path(__file__)),
            counts=counts,
        ),
    )


if __name__ == "__main__":
    _, _, release = selection()
    print(release["counts"], flush=True)
    write(SELECTION, release)
