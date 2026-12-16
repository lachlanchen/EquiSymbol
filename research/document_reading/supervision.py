"""Create weak address supervision from training-only camera and transcription views."""

from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import os
import sys
from time import perf_counter

import numpy as np

from equisymbol import scan_intervals as intervals, scan_plane as plane, scan_vision as vision
from radial.ilm.paper import BookInput
from radial.stream_unlabelled_reader import camera, CAMERA_SHA
from research.glyph_law.inputs import bounds
from research.stream_legend import read, sha, write
from . import archives as a, projection as p, align, credit


RULE = "21700ac905453e851e0c3e9d5327f07d0cb18c41e5e95373fd88a67cc7114eab"
RISK = "a88a8cbd4d6145517fc52c91dadcf823abb23dabd94972ca0a2ec2d8fae40e33"
VIEWS = "692609382914afadba26c9dee759c39623be5d19b28695260ef194fb41a5a73e"
DIR = a.PRIVATE / "selection"
OUT = a.PUBLIC / "supervision.json"
FILES = (
    "marks.u8",
    "geo.i8",
    "ids.i32",
    "fields.i64",
    "locations.i32",
    "queries.i64",
    "ledger.jsonl",
    "ink.npy",
)
CODE = (
    "equisymbol/scan_plane.py",
    "equisymbol/scan_intervals.py",
    "equisymbol/scan_reader.py",
    "research/document_reading/supervision.py",
    "research/document_reading/addresses.cpp",
    "research/document_reading/credit.py",
    "radial/stream_attention_transfer.py",
)
LIMIT = 32
SEED = 602992


def identity(pin):
    if not __debug__ or any(
        sha(a.PUBLIC / k) != v
        for k, v in (("selector.md", RULE), ("support.md", RISK), ("whole-page.md", VIEWS))
    ):
        raise ValueError("Global comparison changed")
    return dict(
        alignment=pin,
        plan=RULE,
        credits=RISK,
        views=VIEWS,
        optical=CAMERA_SHA,
        table=plane.signature(plane.atlas()),
        code={k: sha(k) for k in CODE},
    )


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unauthenticated training fields")
    r = read(OUT)
    if r["binding"] != identity(r["binding"]["alignment"]) or not r["complete"]:
        raise ValueError("Training specification changed")
    for key in FILES:
        if sha(DIR / key) != r["sha256"][key]:
            raise ValueError("Source integrity failed")
    return r


@dataclass(frozen=True)
class Annotated:
    """Training view only. These locations are not predictions."""

    boxes: np.ndarray
    lines: np.ndarray
    runs: np.ndarray
    locations: np.ndarray
    probabilities: np.ndarray
    boundaries: np.ndarray


def supplied(record):
    b = record["rectangles"]
    ix, line = vision.reading_order(b)
    b = b[ix]
    symbols = [record["words"][i] for i in ix]
    lengths = np.array([len(w) for w in symbols], dtype=np.int32)
    boundaries = np.pad(np.cumsum(lengths, dtype=np.int64), [1, 0])
    choices = np.frombuffer("".join(symbols).encode("ascii"), np.uint8).astype(np.int32) - 32
    if (choices < 1).any() or (choices > 94).any() or (lengths < 1).any():
        raise ValueError("Unrepresentable teaching transcript")
    runs = np.zeros((len(choices), 4), np.int32)
    parent = np.repeat(np.arange(len(b)), lengths)
    runs[:, 0] = parent
    runs[:, 3] = choices
    rect = b[parent].copy()
    i = np.arange(len(parent)) - boundaries[parent]
    scale = (rect[:, 2] - rect[:, 0]) / lengths[parent]
    rect[:, 2] = rect[:, 0] + np.ceil((i + 1) * scale).astype(np.int32)
    rect[:, 0] += np.floor(i * scale).astype(np.int32)
    rect[:, 2] = np.minimum(rect[:, 2], b[parent, 2])
    teacher = Annotated(b, line, runs, rect, np.ones(len(choices), np.float32), boundaries)
    d = plane.document(teacher, record["size"])
    if d.support_view() != " ".join(symbols):
        raise ArithmeticError("Training word alignment")
    return d


def labels(codes, offset, size, question):
    """Project all gold source spans to local fields, without clipping or resampling."""
    left, delta = np.divmod(np.asarray(codes, dtype=np.int64), intervals.INTERVAL)
    valid = (offset <= left) & (left + delta < offset + size)
    return ((question + left[valid] - offset) * intervals.INTERVAL + delta[valid]).astype("<i4")


class Data:
    def __init__(self, handles):
        self.handles = handles
        self.cursor = Counter()
        self.counts = {k: Counter() for k in ("observed", "supplied")}
        self.table = plane.Table()
        self.printer = BookInput("trained")
        self.total = 0
        self.queries = set()
        self.seen = set()

    def put(self, k, v):
        self.handles[k].write(np.ascontiguousarray(v).tobytes())

    def add(self, row, observation, original, requests):
        if row["fold"] != "training":
            raise ValueError("Only original training documents")
        views = dict(observed=observation, supplied=original)
        doc = {k: v.support_view() for k, v in views.items()}
        for x in requests:
            key = int(x["questionId"])
            if row["page"] != x["docId"] or key in self.seen or x["data_split"] != "train":
                raise ValueError("Misaddressed training question")
            self.seen.add(key)
            cells = self.printer.stream(x["question"]).blind().cells
            q = self.table.query(cells)
            for number, (name, picture) in enumerate(views.items()):
                summary = self.counts[name]
                summary["all"] += 1
                targets = x["answers"]
                rank, addresses = credit.addresses(doc[name], targets)
                ledger = dict(
                    page=row["index"],
                    question=key,
                    query=plane.signature(cells),
                    view=name,
                    best=[rank.numerator, rank.denominator],
                    targets=addresses,
                    glyphs=len(picture),
                    query_length=len(q),
                )
                reason = None
                if not len(picture):
                    reason = "empty"
                elif not len(q) or len(q) + intervals.INTERVAL + intervals.ALIGN - 1 > intervals.CELLS:
                    reason = "long_query"
                elif intervals.Windows(len(q), len(picture)).count > LIMIT:
                    reason = "outside_fit"
                elif not rank:
                    reason = "no_matching_span"
                if rank:
                    summary["positive"] += 1
                summary["upper_sum"] += float(rank)
                if rank == 1:
                    summary["exact"] += 1
                if reason:
                    summary[reason] += 1
                    ledger.update(status=reason)
                else:
                    ledger.update(status="used", index=self.total)
                    self.queries.add(key)
                    self.store(picture, q, rank, addresses, summary, number)
                    self.total += 1
                self.handles["ledger.jsonl"].write(align.line(ledger))

    def store(self, picture, q, rank, addresses, summary, number):
        left = self.cursor["fields"]
        annotated = set()
        widest = 0
        for ids, marks, xy, (qlen, count), start, windows in plane.fields(q, picture):
            answer = labels(addresses, start, count, qlen)
            annotated.update((answer + (start - qlen) * intervals.INTERVAL).tolist())
            field = (
                self.cursor["keys"],
                qlen,
                count,
                start,
                windows,
                self.cursor["answers"],
                len(answer),
                self.total,
            )
            self.put("fields.i64", np.asarray(field, "<i8"))
            self.put("locations.i32", answer)
            self.put("ids.i32", ids.astype("<i4", copy=False))
            self.put("marks.u8", marks)
            self.put("geo.i8", xy)
            self.cursor.update(keys=len(ids), answers=len(answer), fields=1)
            summary.update(windows=1, visual_positions=len(ids))
            widest = max(widest, len(ids))
        width = (widest + 31) // 32 * 32
        length = self.cursor["fields"] - left
        if annotated != set(addresses) or not 1 <= length <= LIMIT or width > intervals.CELLS:
            raise ArithmeticError("Target lost in partition")
        self.put(
            "queries.i64",
            np.asarray((left, length, width, rank.numerator, rank.denominator, number), "<i8"),
        )
        summary.update(used=1, sites=len(addresses), weight=float(rank) ** 2)


def check_arrays(counters, expected, folder=DIR):
    for folder_key, type_size, n in (
        ("marks.u8", 18, "keys"),
        ("geo.i8", 5, "keys"),
        ("ids.i32", 4, "keys"),
        ("fields.i64", 64, "fields"),
        ("locations.i32", 4, "answers"),
        ("queries.i64", 48, "tasks"),
    ):
        amount = counters[n] if n != "tasks" else expected
        if (folder / folder_key).stat().st_size != type_size * amount:
            raise ValueError("Unaligned visual measurements")


def prepare(pin):
    start = perf_counter()
    os.umask(0o077)
    root = bounds(10, False)
    tag = identity(pin)
    evidence = align.verify(pin)
    source = p.check(evidence["binding"]["projection"], ("order.jsonl.gz",))
    if DIR.exists() or OUT.exists():
        raise FileExistsError("Keep existing projection")
    records = dict(p.transcripts())
    registry = defaultdict(list)
    for x in p.g.w.source():
        registry[x["docId"]].append(x)
    DIR.mkdir()
    with ExitStack() as store:
        handles = {
            name: store.enter_context((DIR / name).open("xb", buffering=1 << 20)) for name in FILES[:-1]
        }
        sink = Data(handles)
        for row, scan, error in align.stored():
            ref = records.pop(row["page"])
            requests = registry.pop(row["page"])
            if row["fold"] != "training":
                continue
            d = plane.document(scan, tuple(row["size"]))
            paper = supplied(ref)
            sink.add(row, d, paper, requests)
            if row["index"] % 500 == 0:
                print(
                    "examples",
                    row["index"],
                    len(sink.seen),
                    sink.total,
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    if records or registry or len(sink.seen) != source["cohort"]["training"]["questions"]:
        raise ArithmeticError("Incomplete source transfer")
    check_arrays(sink.cursor, sink.total)

    @dataclass
    class Reader:
        eye: object
        device: str = "cpu"

    bank = sink.table.bank(Reader(camera(device="cpu").eval().requires_grad_(False))).numpy()
    if not np.isfinite(bank).all():
        raise ArithmeticError("Indeterminate ink")
    np.save(DIR / "ink.npy", bank, allow_pickle=False)
    hashes = {key: sha(DIR / key) for key in FILES}
    size = sum((DIR / k).stat().st_size for k in FILES)
    summary = dict(
        format="document-interval-fields/1",
        binding=tag,
        inventory=sink.cursor,
        questions=len(sink.seen),
        active=len(sink.queries),
        bytes=size,
        views=sink.total,
        stats=sink.counts,
        sha256=hashes,
        shape=list(bank.shape),
        complete=True,
        seconds=perf_counter() - start,
        peak=int((root / "memory.peak").read_text()),
        swap=int((root / "memory.swap.peak").read_text()),
    )
    if not (
        0 < sink.total and size <= (15 << 30) and summary["seconds"] <= 3600 and not summary["swap"]
    ):
        raise RuntimeError("Projection exceeded registered resources")
    write(OUT, summary)
    print("terminal", sha(OUT), sink.total, flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
