"""Select one pictured title and open at most one unchanged training page."""

from base64 import b64decode, b64encode
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

from radial.ilm.library import Library, Entry
from radial.stream_deictic import LIMIT
from radial.stream_dialogue_binding import display
from radial.stream_exchange import dumps, loads
from research import audit_stream_written_sources as sweep
from research import stream_written_cases as plan, emit_stream_renderings as raw
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

BASE = plan.PUBLIC.parent / "library"
LOCAL = plan.FOLDER.parent / "library"
STUDY = BASE / "protocol.md"
NOTE = BASE / "visits.json"
ROWS = LOCAL / "visits.jsonl.gz"
PAPER = "53276894e4115ef20ccf9ca14c4fbd00755b53695cf98769d6cf81f76cd87051"
SEARCH = "da7f18a67917cca799ad59fffdcdd5071810fea2c82cfc7c82cd4bce8ce41cb1"
FIT = Path("evidence/stream-v1/illustrated/referents/insertion/retention/fit.json")
SIGNED = "445492104635bd215238f2bb979965dbc502e73f2639f61593765261e8a2f0e0"
STATE = Path(".local/stream-v1/illustrated/referents/insertion/retention/retained-2.safetensors")
WEIGHTS = "54c9ff488ea7886f187a990b276652d4357b42192db8f94ec487662b0ac4d17e"
CODE = (
    "research/locate_ilm_library.py",
    "radial/ilm/library.py",
    "radial/stream_deictic.py",
    "radial/stream_shelf.py",
    "radial/stream_dialogue_binding.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
    "radial/write_glyphs.py",
)


def sources(pin=PAPER, *, weights=False):
    if (
        not __debug__
        or pin != PAPER
        or sha(STUDY) != pin
        or sha(FIT) != SIGNED
        or read(FIT)["weights"] != WEIGHTS
        or sha(STATE) != WEIGHTS
    ):
        raise ValueError("Need the fixed pointer and study")
    spec, registry = raw.live("address", SEARCH, verify_weights=weights)
    shelf = read(Path(plan.app.BASE))["library"]
    assert shelf["partition"] == "fit" and shelf["counts"]["pages"] == 484756
    bind = dict(
        study=pin,
        fit=SIGNED,
        weights=WEIGHTS,
        reference=SEARCH,
        program={f: sha(f) for f in CODE},
        index=shelf["index"],
        pictures=shelf["tiles"],
    )
    return bind, registry, spec


class Index:
    """A printed-title inverse. No question, token spelling or expected answer."""

    def __init__(self, shelf, joint):
        self.shelf = shelf
        self.joint = joint
        self.requests = 0
        self.calls = 0
        self.info = None
        self.time = 0.0

    def __call__(self, title):
        t = perf_counter()
        self.calls += 1
        key = tuple(self.joint.known(c) for c in title.cells)
        self.info = dict(index=self.shelf.identity, fields=None, status="unreadable")
        result = None
        if None not in key:
            fields = ["".join(key), "entry"]
            self.requests += 1
            self.info.update(fields=fields, status="absent")
            doc = self.shelf.lookup(*fields)
            if doc is not None:
                page = display(self.joint, self.shelf, doc).surface.strip_labels()
                result = Entry(page, sha256(doc.text().encode()).hexdigest())
                self.info.update(
                    status="found", record=result.identity, head=doc.head, source=page.fingerprint
                )
        self.time += perf_counter() - t
        return result


def restore(joint, row):
    if row["wire"] is None:
        if row["visit"]["status"] == "found":
            raise ValueError("Lost page")
        return None
    side = b64decode(row["wire"], validate=True)
    v = joint.read(loads(side, joint)).cells.strip_labels()
    if row["visit"]["source"] != v.fingerprint or len(v) != row["width"]:
        raise ValueError("Wrong article")
    return v


def questions(source, registry):
    for i, q in enumerate(sweep.verify("search", source.illustrations(True), registry)):
        assert q.uid == str(i) and q.length == len(q.page.cells) + 4
        yield q


def project(source, registry, library, stats):
    gap = source.joint.alphabet.spelling.render(b"\n\n")
    assert len(gap) == 2
    n = 0
    times = []
    for i, q in enumerate(questions(source, registry)):
        user = q.page.cells
        n += 1
        row = dict(
            uid=q.uid,
            length=len(user),
            question=user.fingerprint,
            reference=None,
            wire=None,
            width=0,
            visit=dict(status="too_long", fields=None),
        )
        if len(user) <= LIMIT:
            t = perf_counter()
            visit = library.visit(user)
            times.append(perf_counter() - t)
            row.update(reference=visit.reference.record(), visit=library.collection.info)
            assert (
                visit.reference.question == user
                and visit.reference.title.cells
                == user.cells[row["reference"]["left"] : row["reference"]["right"]]
            )
            if visit.entry is not None:
                page = visit.entry.page
                row.update(
                    wire=b64encode(dumps(source.joint.encode(page))).decode("ascii"), width=len(page)
                )
                assert restore(source.joint, row) == page
                if len(user) + len(page) + 6 > 4096:
                    row["visit"]["status"] = "too_long"
                else:
                    assert plan.Page.query(visit.prompt(gap)) == plan.app.illustrated(
                        user, page, source.joint
                    )
        if n % 128 == 0:
            print("questions", n, "requests", library.collection.requests, flush=True)
        yield row
    assert n == 1024 and library.collection.calls == len(times)
    stats.update(
        questions=n,
        selected=len(times),
        requests=library.collection.requests,
        visits_seconds=sum(times),
        lookup_seconds=library.collection.time,
        median_ms=1000 * sorted(times)[len(times) // 2],
    )


def verified(pin, *, weights=False):
    if not __debug__ or sha(NOTE) != pin:
        raise ValueError("Need original visit manifest")
    bind, registry, spec = sources(weights=weights)
    note = read(NOTE)
    if note["bind"] != bind:
        raise ValueError("Changed question reader")
    saved = list(load_rows(ROWS, note["visits"]))
    if len(saved) != 1024 or any(r["uid"] != str(i) for i, r in enumerate(saved)):
        raise ValueError("Changed order")
    return registry, spec, saved


def main(protocol):
    start = perf_counter()
    root = cpu()
    if ROWS.exists() or NOTE.exists():
        raise FileExistsError("Sealed visits")
    bind, registry, _ = sources(protocol, weights=True)
    source = plan.Sources()
    with closing(plan.app.library()) as shelf:
        index = Index(shelf, source.joint)
        reader = Library.load(STATE, WEIGHTS, index)
        parameters = sum(p.numel() for p in reader.pointer.net.parameters())
        assert parameters == 329522
        stats = dict(ready_seconds=perf_counter() - start)
        signature = save_rows(ROWS, project(source, registry, reader, stats))
    rows = list(load_rows(ROWS, signature))
    sizes = read(Path(plan.app.BASE))["library"]
    sizes = {k: Path(sizes[k]).stat().st_size for k in ("file", "pictures")}
    counted = Counter(r["visit"]["status"] for r in rows)
    lengths = [r["length"] for r in rows]
    write(
        NOTE,
        dict(
            bind=bind,
            visits=signature,
            measurements=stats,
            counts=counted,
            lengths=dict(shortest=min(lengths), longest=max(lengths), total=sum(lengths)),
            parameters=parameters,
            reader_bytes=STATE.stat().st_size,
            library_bytes=sizes,
            cost=receipt(root, start),
        ),
    )
    print("complete", sha(NOTE), stats, counted, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
