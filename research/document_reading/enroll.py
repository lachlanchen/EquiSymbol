"""Reserve complete original scans and plain questions without reading validation answers."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import os
import sys
from time import perf_counter

from equisymbol import scan_pixels as px, scan_plane as plane
from research.glyph_law.inputs import bounds
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from . import archives as a, projection as p

RULE = "0a35b018a7f4d466f9f9c047436f45f5d505b1e47b262897586791399616b308"
TRAINING = "21700ac905453e851e0c3e9d5327f07d0cb18c41e5e95373fd88a67cc7114eab"
PUBLIC = a.PUBLIC / "reservation.json"
LEDGER = a.PRIVATE / "originals.jsonl.gz"
ASK = ("questionId", "docId", "ucsf_document_id", "ucsf_document_page_no", "data_split", "question")
PICTURE = (*ASK, "image")
N = 5349
PANELS = 256
SEED = 602990
CODE = (
    "research/document_reading/enroll.py",
    "research/document_reading/projection.py",
    "research/document_reading/archives.py",
    "equisymbol/scan_pixels.py",
    "equisymbol/scan_plane.py",
    "research/stream_exam_kit.py",
    "radial/ilm/paper.py",
)


def binding(pin):
    if (
        not __debug__
        or not pin
        or sha(p.OUT) != pin
        or sha(a.PUBLIC / "validation.md") != RULE
        or sha(a.PUBLIC / "selector.md") != TRAINING
    ):
        raise ValueError("Checking original files and rules before any validation read")
    return dict(
        rule=RULE,
        training=TRAINING,
        train_pages=pin,
        archives=a.SIGNATURE,
        files={path.name: x["sha256"] for path, _, x in a.entries("validation")},
        code={k: sha(k) for k in CODE},
        columns=list(PICTURE),
        atlas=plane.signature(plane.atlas()),
    )


def token(data):
    return sha256(data).hexdigest()


def tag(value):
    return token(value.encode("utf8"))


def profile(row):
    if row["data_split"] != "val":
        raise ValueError("Expected validation-only files")
    return dict(
        id=int(row["questionId"]),
        page=int(row["docId"]),
        document=row["ucsf_document_id"],
        number=int(row["ucsf_document_page_no"]),
        question=row["question"],
    )


def acquire():
    """Read the six sources, including the original image. No answer column."""
    if "answers" in PICTURE or "question_types" in PICTURE:
        raise ValueError("Source fields only")
    requests = []
    pages = {}
    compressed = {}
    for path, _, info in a.entries("validation"):
        for x in p.open_shard(path, info, list(PICTURE)):
            if set(x) != set(PICTURE):
                raise ValueError("Unexpected columns")
            row = profile(x)
            page = row["page"]
            data = x["image"]["bytes"]
            digest = token(data)
            if page not in pages:
                ink = px.picture(data)
                pages[page] = dict(
                    page=page,
                    document=row["document"],
                    number=row["number"],
                    pixels=px.fingerprint(ink),
                    encoded=digest,
                    shape=list(ink.shape),
                )
                compressed[page] = data
            b = pages[page]
            if digest != b["encoded"] or any(row[k] != b[k] for k in ("document", "number")):
                raise ValueError("Inconsistent page identity")
            requests.append(dict(index=len(requests), **row))
    if (
        len(requests) != N
        or len({r["id"] for r in requests}) != N
        or len(pages) != 1286
        or len({r["document"] for r in requests}) != 938
    ):
        raise ValueError("Unexpected source geometry")
    return requests, pages, compressed


def previous(pin):
    m = p.check(pin, ("order.jsonl.gz",))
    archive = list(p.order())
    if len(archive) != m["n_pages"]:
        raise ValueError("Missing training image hashes")
    seen = {}
    for path, _, info in a.entries("training"):
        for x in p.open_shard(path, info, ["data_split", "questionId", "question"]):
            q = int(x["questionId"])
            if x["data_split"] != "train" or q in seen:
                raise ValueError("Training question manifest")
            seen[q] = tag(x["question"])
    if len(seen) != 39463:
        raise ValueError("Incomplete original training list")
    return archive, seen


def donors(pages):
    ids = list(pages)
    out = {}
    for i, j in enumerate(ids):
        source = pages[j]
        for k in ids[i + 1 :] + ids[:i]:
            if all(source[f] != pages[k][f] for f in ("document", "pixels")):
                out[j] = k
                break
        else:
            raise ValueError("Need a second document with a different physical image")
    return out


def subset(rows, cap=PANELS):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["document"]].append(row)
    if len(grouped) < cap:
        raise ValueError("No timing replacements")
    keys = sorted(grouped, key=lambda v: tag(f"document/{SEED}/{v}"))[:cap]
    return [min(grouped[k], key=lambda r: tag(f"single/{SEED}/" + str(r["id"])))["index"] for k in keys]


def arrange(rows, pages, training, seen, cap=PANELS, renderer=plane.picture_query):
    compare = {k: {x[k] for x in training} for k in ("document", "page", "encoded", "pixels")}
    overlap = {i: {k: x[k] in s for k, s in compare.items()} for i, x in pages.items()}
    affected = {
        pages[i]["document"]
        for i, bits in overlap.items()
        if any(bits[f] for f in ("document", "encoded", "pixels"))
    }
    timed = {k: i for i, k in enumerate(subset(rows, cap))}
    donor = donors(pages)
    questions = set(seen.values())
    reserved = []
    for i, r in enumerate(rows):
        if i != r["index"]:
            raise ValueError("Input order changed")
        rendered = renderer(r["question"])
        pic = pages[r["page"]]
        fingerprint = tag(r["question"])
        reserved.append(
            dict(
                **r,
                **{k: pic[k] for k in ("encoded", "pixels", "shape")},
                donor=donor[r["page"]],
                timing=timed.get(i),
                clean=r["document"] not in affected,
                query=plane.signature(rendered),
                length=len(rendered),
                exposure=dict(
                    **overlap[r["page"]], identifier=r["id"] in seen, wording=fingerprint in questions
                ),
            )
        )
    return reserved


def summary(rows):
    def counts(seq):
        return dict(
            questions=len(seq),
            unique=len({x["question"] for x in seq}),
            pages=len({x["page"] for x in seq}),
            sources=len({x["document"] for x in seq}),
            files=len({x["encoded"] for x in seq}),
            pictures=len({x["pixels"] for x in seq}),
        )

    fields = Counter(k for x in rows for k, v in x["exposure"].items() if v)
    return dict(
        all=counts(rows),
        disjoint=counts([x for x in rows if x["clean"]]),
        timed=counts([x for x in rows if x["timing"] is not None]),
        exposure={k: fields[k] for k in rows[0]["exposure"]},
        longest=max(x["length"] for x in rows),
        empty=sum(not x["length"] for x in rows),
    )


def selected(rows):
    z = sorted((x for x in rows if x["timing"] is not None), key=lambda x: x["timing"])
    if [x["index"] for x in z] != subset(rows) or [x["timing"] for x in z] != list(range(PANELS)):
        raise ValueError("Unexpected timing sample")
    return z


def verify(pin):
    if not pin or sha(PUBLIC) != pin:
        raise ValueError("Supply source reservation digest")
    x = read(PUBLIC)
    rows = list(load_rows(LEDGER, x["source"]))
    if (
        x["binding"] != binding(x["binding"]["train_pages"])
        or x["counts"] != summary(rows)
        or len(rows) != N
        or any(r["index"] != i for i, r in enumerate(rows))
        or not x["complete"]
    ):
        raise ValueError("Original source panel changed")
    selected(rows)
    return rows


def originals(pin):
    saved = verify(pin)
    requests, pages, data = acquire()
    swapped = donors(pages)
    for raw, r in zip(requests, saved, strict=True):
        page = pages[r["page"]]
        if (
            any(r[k] != v for k, v in raw.items())
            or any(r[k] != v for k, v in page.items())
            or swapped[r["page"]] != r["donor"]
        ):
            raise ValueError("Mismatched original validation input")
    return saved, data


def cost(cg, start):
    extra = dict(
        seconds=perf_counter() - start,
        peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
    )
    if extra["seconds"] > 5400 or extra["peak"] > 10 << 30 or extra["swap"]:
        raise RuntimeError("CPU budget")
    return extra


def main(pin):
    start = perf_counter()
    os.umask(0o077)
    cg = bounds(10, False)
    if PUBLIC.exists() or LEDGER.exists():
        raise FileExistsError("Use the frozen roster")
    b = binding(pin)
    archive, training = previous(pin)
    rows, pages, _ = acquire()
    reserved = arrange(rows, pages, archive, training)
    selected(reserved)
    stats = summary(reserved)
    print("reserved", stats, flush=True)
    source = save_rows(LEDGER, reserved)
    if list(load_rows(LEDGER, source)) != reserved:
        raise ValueError("Private readback")
    write(PUBLIC, dict(binding=b, counts=stats, source=source, cost=cost(cg, start), complete=True))
    print("terminal", sha(PUBLIC), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
