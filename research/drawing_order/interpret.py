"""Interpret and grade the original reply pixels after complete collection."""

from functools import lru_cache
import os
import sys
from time import perf_counter

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read
from research.glyph_composition import grade as old
from . import train as t, sources as s, emit as e

INDEX = s.PUBLIC / "readings.json"
TABLE = s.HOME / "readings.jsonl.gz"


def check(pin):
    release = e.verify(pin)
    history = old.verify(s.GRADE)
    assert history["bindings"]["freeze"] == s.RELEASE
    return dict(
        freeze=pin,
        replies=release["records"],
        grades=s.GRADE,
        original=history["ledger"],
        scoring=history["bindings"],
        program=sha(s.CODE / "interpret.py"),
    )


def merge(key, prior, current):
    for field, v in key.items():
        assert prior[field] == v
    previous = {k: v for k, v in prior.items() if k not in (*key, "grades")}
    assert previous == {k: v for k, v in current.items() if k != "grades"}
    refs = prior["grades"]
    assert "combined" in refs and not set(refs).intersection(t.ARMS)
    for arm in set(current["grades"]) & set(refs):
        assert current["grades"][arm] == refs[arm]
    current["grades"].update(refs)


def rows(spec):
    src = s.a.plan.Sources()
    frozen = old.reader.pen.visual.Interpreter.load(spec["scoring"]["interpreter"])
    names = lru_cache(maxsize=16384)(src.joint.known)
    palette = e.g.palette((s.d.DATA / "pixels.npy").read_bytes())
    assert sha(s.d.DATA / "pixels.npy") == read(s.d.NOTE)["files"]["pixels.npy"]
    pictures = old.interpretations(src, s.a.verify(s.INPUT))
    previous = old.previous_answers()
    expected = old.dictionary_labels()
    raw = load_rows(e.REPLIES, spec["replies"])
    archived = load_rows(old.TABLE, spec["original"])
    first = load_rows(e.g.paths("primary")[1], spec["scoring"]["files"][0])
    for changed, cases in ((True, s.requests(src, t.DATA)), (False, s.a.cases(src))):
        for i, req in enumerate(cases):
            r = next(raw)
            key = req.key()
            assert r["reworded"] == changed and r["query"] == key
            predictions = r["results"]
            drafts = {
                name: e.g.recover(req, palette, y) for name, y in predictions.items() if name != "full"
            }
            if not changed:
                prior = next(archived)
                original = next(first)
                assert original["query"] == key
                combined = e.g.recover(req, palette, original["results"]["combined"])
                assert combined.ink.fingerprint == prior["grades"]["combined"]["hash"]
                drafts["combined"] = combined
            if req.kind == "dictionary":
                details = old.reference_table(src.joint, req, drafts, expected, palette)
            else:
                answers = {name: resp.display(src.joint) for name, resp in drafts.items()}
                if changed:
                    question = e.g.prompt_for_previous(src, req, i)
                    reply = old.reader.prior.recover(question, predictions["full"])
                    answer = old.reader.prior.inspect(reply, frozen, names)
                    if reply is not None:
                        assert answer["hash"] == reply.cells.fingerprint
                    answers["full"] = answer
                details = old.grade_images(req, answers, pictures, previous)
            if not changed:
                merge(key, prior, details)
            yield dict(**key, **details, reworded=changed)
            if (i + 1) % 512 == 0:
                print("checked", changed, i + 1, flush=True)
        assert i + 1 == (1024 if changed else 5120)
    for it in (raw, archived, first, expected):
        assert next(it, None) is None


def verify(pin):
    q = s.check.read(INDEX, pin)
    assert q["bindings"] == check(q["bindings"]["freeze"])
    s.check.check(TABLE, q["ledger"])
    return q


def run(pin):
    root = s.bounds(8, False)
    start = perf_counter()
    if TABLE.exists() or INDEX.exists():
        raise FileExistsError(TABLE)
    links = check(pin)
    digest = save_rows(TABLE, rows(links))
    n = sum(1 for _ in load_rows(TABLE, digest))
    assert n == 6144
    write(INDEX, dict(bindings=links, ledger=digest, requests=n, cost=e.g.receipt_for_seal(root, start)))
    print("assessed", n, sha(INDEX), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    run(*sys.argv[1:])
