"""Probe the same book and the same images in a clean, offline process."""

import sys
import site
import json
from pathlib import Path
from hashlib import sha256


ROOT = Path(sys.argv[1]).resolve()
TREE = Path(sys.argv[2]).resolve()
assert sys.flags.isolated and not Path.cwd().is_relative_to(TREE)
assert ROOT == TREE or not ROOT.is_relative_to(TREE)
sys.path[:0] = [str(ROOT), site.getusersitepackages()]
violations = []


def guard(name, args):
    if name == "open" and isinstance(args[0], str) and ROOT != TREE:
        if Path(args[0]).resolve().is_relative_to(TREE):
            violations.append("source")
            raise RuntimeError("Repository opened")
    if name == "socket.connect":
        violations.append("network")
        raise RuntimeError("Network connection")


sys.addaudithook(guard)
import equisymbol as eq  # noqa: E402


def rejected(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("Invalid operation succeeded")


def h(value):
    return sha256(value).hexdigest()


from equisymbol.desk import Desk, CORRECTION  # noqa: E402
from equisymbol.library import Dictionary  # noqa: E402
from equisymbol.optics import OpticalInput  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
inputs = Path(sys.argv[3])
q = "Please show 山 with its pinyin and tone. Print a bronze inscription example, followed by a seal script example, and quote the entry for the origin in English."


def trace(r):
    info, files = r.bundle()
    assert not violations and info["status"] == r.status
    assert info["files"] == {k: h(v) for k, v in files.items()}
    return dict(
        status=r.status,
        files=info["files"],
        evidence=h(json.dumps(info, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()),
        page=info["page"]["visual"] if info["page"] else None,
        subject=r.subject.fingerprint,
        observed=r.observed.fingerprint,
    )


def main():
    assert h(CORRECTION[0].read_bytes()) == CORRECTION[1]
    page = eq.Folio.read((inputs / "source.png").read_bytes())
    a = Desk({"山": page}, writer=inputs / "export")
    record = a.ask(q)
    assert record.status == "generated" and record.page == page
    assert record.subject == a.stream("山").visual == record.observed
    assert "emission" in record.answer.trace
    info, files = record.bundle()
    assert eq.Folio.read(files["answer.png"]) == record.answer.visual
    assert a.stream(files["question.html"]).visual == a.stream(q).visual
    assert a.stream(files["draft.html"]).visual.fingerprint == info["answer"]["draft"]["visual"]
    citations = [r for r in record.answer.origin if r["action"] == "lift"]
    assert citations
    replay = a.ask(files["question.html"], pictures_only=True)
    assert replay.answer.visual == record.answer.visual and replay.answer.stop == record.answer.stop
    assert replay.answer.origin == record.answer.origin
    assert "reading" not in replay.bundle()[0]["answer"]
    missing = a.with_pages({}).ask(q)
    assert missing.status == "absent" and missing.answer is None
    another = a.with_pages([("山", "A new note about mountains.")])
    new = another.ask(q, locate_only=True)
    assert new.status == "located" and new.page == a.stream("A new note about mountains.").visual
    assert new.subject == record.subject and a.reader.pointer is another.reader.pointer
    rejected(lambda: a.with_pages([("山", "one"), ("山", "two")]))
    with Dictionary(inputs / "library") as dictionary:
        fixed = Desk(dictionary).ask(q)
        assert fixed.page == page and fixed.subject == record.subject and fixed.status == "located"
    photo = (inputs / "screen.png").read_bytes()
    raw = a.with_pages({}).ask(photo)
    matched = a.with_pages({}).ask(photo, match=True)
    exp = matched.query.exposure
    assert isinstance(a.optics, OpticalInput) and Path(eq.__file__).resolve().is_relative_to(ROOT)
    assert exp.original.visual == raw.query.visit.reference.question
    assert exp.working.visual == matched.query.visit.reference.question
    loc = matched.query.visit.reference.address
    assert matched.observed == loc.cells(exp.original.visual)
    assert matched.subject == loc.cells(exp.working.visual)
    assert len(exp.original) and len(exp.original) == len(exp.working)
    token = a.ask(eq.Pieces.native(a.stream(q).projection.tokens()), locate_only=True)
    assert token.page == page and token.query.visit.reference == record.query.visit.reference
    return dict(
        token=trace(token),
        illustrated=trace(record),
        correction=CORRECTION[1],
        actions=len(record.answer.origin),
        stop=record.answer.stop,
        lifts=len(citations),
        replay=trace(replay),
        absent=trace(missing),
        new_page=trace(new),
        training_page=trace(fixed),
        photo=dict(raw=trace(raw), matched=trace(matched), sites=len(exp.original)),
        forbidden=violations,
    )


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, allow_nan=False))
