"""Obtain complete illustrated answers. Only the generated title can address the catalogue."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch

from radial.stream_dialogue_binding import display, LAYOUTS
from radial.stream_dialogue_room import release
from radial.stream_exchange import dumps, loads
from radial.stream_joint_consultation import ConsultationWriter
from radial.stream_visible_decode import WRITER
from research import stream_joint_questions as data
from research import emit_stream_dialogue as writer
from research.stream_exam_kit import load_rows, save_rows
from research.stream_history_pairs import h
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

OUT = data.OUT
PRIVATE = data.LOCAL
MODEL = "radial/stream_joint_consultation.py"
FILE = "research/emit_stream_joint_replies.py"
PANEL = "bb5dcda046a6f46a4b5df5ea59f08c593bb35fa178008dfd96e532fb1a010223"
SMALL = "2cb53f83b64792e5befd9b9eb2f6f6f2747d495b69854e29952c8db8d3cf5425"
FITS = {"native": WRITER, "small": SMALL}
FREEZE = OUT / "freeze.json"


def pins():
    assert sha(data.REPORT) == PANEL and writer.lookup.CHOICE == WRITER
    release("small", SMALL)
    files = [
        MODEL,
        FILE,
        "radial/stream_visible_decode.py",
        "radial/stream_source_evidence.py",
        "radial/stream_visible_law.py",
        "radial/stream_dialogue_room.py",
        "radial/stream_dialogue_binding.py",
        "research/emit_stream_dialogue.py",
        "research/stream_joint_questions.py",
        "research/stream_exam_kit.py",
    ]
    return writer.signatures() | data.pins() | {f: sha(f) for f in files}


@contextmanager
def engine(arm):
    w = ConsultationWriter.load(arm, FITS[arm], device="cuda")
    try:
        w.agent.model.shelf = data.Edition(w.agent.model.shelf)
        yield w
    finally:
        w.agent.close()


def paths(job):
    assert job == "index" or job in FITS or job in ["single-" + k for k in FITS]
    return OUT / (job + ".json"), PRIVATE / job


def read_rows(folder, inventory, name):
    return list(load_rows(folder / (name + ".jsonl.gz"), inventory["files"][name]))


def authenticated(job, code, source):
    public, folder = paths(job)
    if not code or sha(public) != code:
        raise ValueError("Missing signed results " + job)
    a = read(public)
    assert a["job"] == job and a["source"] == source and a["pins"] == pins() and a["weights"] == FITS
    return a, folder


def indexed(code):
    d, folder = authenticated("index", code, PANEL)
    questions = data.source_only(PANEL)
    choices = read_rows(folder, d, "choices")
    pages = read_rows(folder, d, "pages")
    j = 0
    for i, (c, q) in enumerate(zip(choices, questions, strict=True)):
        assert c["id"] == i and c["question"] == q["sha"]
        if c["record"] is None:
            continue
        for layout in LAYOUTS:
            r = pages[j]
            assert (r["id"], r["example"], r["layout"], r["record"]) == (j, i, layout, c["record"])
            assert r["packet"] == q["packet"] and r["question"] == q["sha"]
            j += 1
    assert j == len(pages) == d["n"] and len(choices) == 512
    assert {f.name for f in folder.iterdir()} == {"choices.jsonl.gz", "pages.jsonl.gz"} | {
        r["article"] for r in pages
    }
    for address in {r["article"] for r in pages}:
        assert sha(folder / address) == address
    return questions, choices, pages


def charge(v):
    return dict(
        prompt=v.title.prompt,
        actions=v.title.result.actions,
        key=v.literal,
        stop=v.title.result.stop,
        raw=v.title.result.raw,
        valid=v.title.result.valid_utf8,
        visual=v.title.result.visual.fingerprint,
        record=h(v.page.text()) if v.page else None,
    )


def timed():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def consult(dest):
    start = perf_counter()
    questions = data.source_only(PANEL)
    _, other = writer.compare.lexicons()
    records = []
    choices = []
    t = timed()
    with engine("native") as w:
        restored = timed() - t
        lookup = 0.0
        pages = {}
        for i, q in enumerate(questions):
            packet = (data.FOLDER / q["packet"]).read_bytes()
            req = w.agent.see(loads(packet, w.joint))
            assert req.seen.folio.fingerprint == q["fingerprint"]
            t = timed()
            response = w.consult(req)
            elapsed = timed() - t
            lookup += elapsed
            rec = dict(id=i, question=q["sha"], seconds=elapsed, **charge(response))
            choices.append(rec)
            if response.page is not None:
                for layout in LAYOUTS:
                    k = (rec["record"], layout)
                    if k not in pages:
                        d = display(w.joint, w.agent.model.shelf, response.page, layout)
                        ink, shown = data.transport.round_trip(w.joint, d.surface)
                        key = h(ink)
                        if not (dest / key).exists():
                            (dest / key).write_bytes(ink)
                        pages[k] = key, shown
                    key, shown = pages[k]
                    desc = data.transport.describe(w.joint, other, shown, req.seen.folio)
                    records.append(
                        dict(
                            id=len(records),
                            example=i,
                            question=q["sha"],
                            packet=q["packet"],
                            layout=layout,
                            record=rec["record"],
                            article=key,
                            **desc,
                        )
                    )
            if (i + 1) % 64 == 0:
                print("consultations", i + 1, len(records) // 3, lookup, flush=True)
    return dict(
        files=dict(
            choices=save_rows(dest / "choices.jsonl.gz", choices),
            pages=save_rows(dest / "pages.jsonl.gz", records),
        ),
        n=len(records),
        requests=len(choices),
        records=len(pages) // 3,
        restore=restored,
        lookup=lookup,
        seconds=perf_counter() - start,
    )


def palette(native, pages):
    signatures = {}
    a = {}
    bank = []
    folder = paths("index")[1]
    for page in pages:
        address = page["article"]
        if address not in signatures:
            surface = writer.lookup.restore(native, folder, address)
            seq = []
            for g in surface.cells:
                if g.text is not None or g.digest in seq:
                    continue
                seq.append(g.digest)
                if g.digest not in a:
                    a[g.digest] = len(bank)
                    bank.append(g)
                assert bank[a[g.digest]] == g
            signatures[address] = seq
        assert signatures[address] == page["bank"]
    return a, bank


@torch.inference_mode()
def produce(dest, arm, code):
    _, choices, pages = indexed(code)
    native, other, model, eyes, sizes, restore = writer.turn(arm, FITS[arm])
    t = timed()
    bank, cells = palette(native, pages)
    indices = list(range(len(pages)))
    prompts = writer.requests(pages, indices, bank, arm)
    vectors = writer.see(cells, eyes)
    setup = timed() - t
    answers, report = writer.emit(
        model, native if arm == "native" else other, vectors, prompts, indices, native=arm == "native"
    )
    if arm == "native":
        model.agent.close()
    return dict(
        files=dict(replies=save_rows(dest / "replies.jsonl.gz", answers)),
        requests=len(choices),
        n=len(answers),
        report=report,
        restore=restore,
        setup=setup,
        sizes=sizes,
        originals=len(cells),
    )


def verify(primary, pins_map):
    questions, choices, pages = indexed(primary)
    assert set(pins_map) == set(FITS)
    by_arm = {}
    for arm, proof in pins_map.items():
        d, folder = authenticated(arm, proof, primary)
        by_arm[arm] = read_rows(folder, d, "replies")
        assert [r["id"] for r in by_arm[arm]] == list(range(len(pages)))
        assert len(pages) == d["report"]["n"] == d["n"]
    return questions, choices, pages, by_arm


def frozen(key):
    if not key or sha(FREEZE) != key:
        raise ValueError("Both writers must finish before any labels are joined")
    x = read(FREEZE)
    assert x["pins"] == pins() and x["panel"] == PANEL
    return verify(x["index"], x["replies"])


def seal(primary, native, small):
    t = perf_counter()
    cg = cpu()
    assert not FREEZE.exists()
    proofs = dict(native=native, small=small)
    asks, c, pages, results = verify(primary, proofs)
    write(
        FREEZE,
        dict(
            index=primary,
            replies=proofs,
            panel=PANEL,
            pins=pins(),
            requests=len(asks),
            actual=sum(bool(x["record"]) for x in c),
            layouts=len(pages),
            observed=sum(map(len, results.values())),
            cost=receipt(cg, t),
        ),
    )
    print("freeze", sha(FREEZE), flush=True)


@torch.inference_mode()
def single(dest, arm, code):
    """Fresh serial requests from the first eight families, including a new title lookup."""
    questions = data.source_only(PANEL)
    assert sha(FREEZE) == code and read(FREEZE)["panel"] == PANEL
    restored = timed()
    answers = []
    with engine(arm) as w:
        setup = timed() - restored
        for q in questions[:32]:
            msg = (data.FOLDER / q["packet"]).read_bytes()
            start = timed()
            result = w(loads(msg, w.joint), policy="path", limit=256)
            elapsed = timed() - start
            assert result.visit is not None
            saved = dict(
                id=q["example"], seconds=elapsed, choice=charge(result.visit), evidence=result.evidence
            )
            if result.reply is not None:
                turn = result.reply
                v = turn.result
                for tag, obj in [
                    ("document", result.document),
                    ("answer", turn.visual),
                    ("early", turn.physical()),
                ]:
                    packet = dumps(w.joint.encode(obj))
                    assert w.joint.read(loads(packet, w.joint)).cells.fingerprint == obj.fingerprint
                    saved[tag] = h(packet)
                    (dest / h(packet)).write_bytes(packet)
                saved.update(
                    prompt=turn.prompt,
                    actions=v.actions,
                    stop=v.stop,
                    visual=v.visual.fingerprint,
                    raw=v.raw,
                    bank=[g.digest for g in turn.source.cells],
                    path=turn.certificate(),
                )
            answers.append(saved)
            if len(answers) % 8 == 0:
                print("individual", len(answers), timed() - restored, flush=True)
    return dict(
        files=dict(serial=save_rows(dest / "serial.jsonl.gz", answers)), n=len(answers), restore=setup
    )


def main(job, source, *args):
    if job == "freeze":
        return seal(source, *args)
    target, folder = paths(job)
    assert not args and not target.exists() and not folder.exists()
    t = perf_counter()
    cv2.setNumThreads(1)
    pinned = pins()
    writer.lookup.gpu()
    torch.cuda.set_per_process_memory_fraction(
        (19 * 2**30) / torch.cuda.get_device_properties(0).total_memory
    )
    with TemporaryDirectory(dir=PRIVATE) as path:
        temp = Path(path)
        if job == "index":
            assert source == PANEL
            report = consult(temp)
        elif job in FITS:
            report = produce(temp, job, source)
        else:
            report = single(temp, job[7:], source)
        assert pinned == pins()
        report.update(pins=pinned, weights=FITS, job=job, source=source, cost=writer.lookup.end_cost(t))
        assert report["cost"]["allocated"] <= 19 * 2**30
        temp.rename(folder)
    write(target, report)
    print(job, sha(target), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
