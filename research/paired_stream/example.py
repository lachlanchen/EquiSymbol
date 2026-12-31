"""Read both streams of the published note. Include the one-turn follow-up."""

import json
from pathlib import Path
import sys
from time import perf_counter
from subprocess import run, PIPE
from equisymbol.paired_stream import parts, PairedStrip
from research.visual_desk.browser import pictured
from research.visual_desk.nhc import checked, sha
from research.visual_desk.linked import INPUT
from . import base as b

PUBLISHED = b.PUBLIC / "camera"
EX = b.OUT / "example"
COMMAND = Path.home() / ".local/bin/ilm-glyphs"


def setup():
    case = json.loads(checked(b.PUBLIC / "camera.json", b.DESK))
    x = json.loads(checked(INPUT, case["bindings"][str(INPUT)]))
    questions = [pictured(q["question"]["text"]) for q in x["turns"][:4]]
    page = pictured(x["page"]["text"])
    for f, pin in case["files"].items():
        if Path(f).is_relative_to(PUBLISHED):
            assert sha(Path(f)) == pin
    assert (PUBLISHED / "page.png").read_bytes() == page
    assert all(
        sha(q) == row["question_png"]
        for q, row in zip(questions, case["shots"], strict=True)
    )
    return case, page, questions


def fresh(p, q):
    exe = Path("tools/ilm-glyphs")
    assert COMMAND.resolve() == exe.resolve()
    # Use an absolute input filename to exercise an ordinary call from a
    # different directory. This command runs a fresh restore in its own scope.
    dest = b.WORK / "command"
    cmd = [
        str(COMMAND),
        "ask",
        "--reader",
        "printed",
        "--page-file",
        str(p.resolve()),
        "--question-file",
        str(q.resolve()),
        "--out",
        str(dest.resolve()),
    ]
    t = perf_counter()
    proc = run(cmd, cwd=b.WORK, stdout=PIPE, stderr=PIPE, timeout=180)
    end = perf_counter() - t
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1000:])
    item = json.loads((dest / "record.json").read_bytes())
    assert all(sha(dest / f) == h for f, h in item["files"].items())
    assert item["input"] == item["question_input"] == "paired"
    return dict(
        seconds=end,
        record=sha(dest / "record.json"),
        launcher=sha(exe),
        state=b.canonical(b.state(item)),
    )


def main(pin):
    b.cpu()
    check = json.loads(checked(b.OUT / "comparison.json", pin))
    replay = json.loads(checked(b.OUT / "replay.json", check["replay"]))
    assert all(replay[k] == v for k, v in b.bindings().items())
    ex, page, qs = setup()
    EX.mkdir()
    reader, cold = b.restore()
    entries, seconds = b.packets(reader, page, qs, EX)
    files = [EX / f["file"] for f in entries]
    stream, *question = [
        checked(f, entry["sha"]) for f, entry in zip(files, entries, strict=True)
    ]
    first = reader.ask(parts(stream)[0], parts(question[0])[1])
    old = ex["reentry"]
    assert (
        sha(first.emission.eqg) == old["answer"]
        and sha(first.emission.png) == old["answer_png"]
    )
    assert old["page"] == sha(parts(stream)[0]) and old["question"] == sha(
        parts(question[0])[1]
    )
    attempts = []
    prev = None
    for i, (photo, q, original) in enumerate(
        zip(qs, question, ex["shots"], strict=True)
    ):
        options = {} if i != 3 else dict(previous=prev)
        a = reader.ask(page, photo, **options)
        c = reader.ask(stream, q, **options)
        assert all(
            PairedStrip.from_answer(ans, "page").eqr == stream
            and PairedStrip.from_answer(ans, "question").eqr == q
            for ans in (a, c)
        )
        assert (
            c.record["used_previous"]
            == a.record["used_previous"]
            == original["previous"]
        )
        assert (
            sha(a.emission.eqg) == original["answer"]
            and sha(a.emission.png) == original["answer_png"]
        )
        assert (
            sha(a.page.eqg) == original["page"]
            and sha(a.strips["question"].eqg) == original["question"]
        )
        state = b.canonical(b.state(a.record))
        other = b.canonical(b.state(c.record))
        prev = c.strips["question"]
        attempts.append(
            dict(
                id=original["name"],
                state=state,
                decision=b.canonical(b.choice(a.record)),
                paired=other,
                equal=state == other,
                action=c.record["action"],
                previous=c.record["used_previous"],
                locations=c.record["locations"],
                answer=sha(c.emission.eqg),
                image=sha(c.emission.png),
                text=c.emission.text,
            )
        )
    del reader
    direct = fresh(*files[:2])
    passed = (
        all(x["equal"] for x in attempts) and direct["state"] == attempts[0]["paired"]
    )
    b.close(
        "example",
        dict(
            comparison=pin,
            original=b.DESK,
            program=sha(Path(__file__)),
            inputs=entries,
            creation=seconds,
            restore=cold,
            raw=dict(answer=old["answer"], text=first.emission.text),
            trials=attempts,
            cli=direct,
            passed=passed,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
