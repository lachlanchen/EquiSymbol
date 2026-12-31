"""Reopen the delivered example as physical marks from a fresh Python process."""

from pathlib import Path
from time import perf_counter
import sys
import torch
from equisymbol.day import reader
from equisymbol.responsive_page import Reader
from equisymbol import linked_question as links
from research.visual_dialogue import common as c

SITE = c.BASE / "question-desk"


def returned(raw, z):
    answer = raw[0].answer
    if answer is None:
        assert z["action"] == "declined" and z["packet"] is None
        return False
    assert (
        answer.operation == z["action"]
        and c.digest(answer.packet().payload) == z["packet"]
    )
    return True


def replay(service, root, results, k, text, n):
    files = results["files"]

    def material(which):
        if "-print-" in k:
            name = f"inputs/{k}-{which}.png"
            return c.check(root / name, files[name]).read_bytes()
        return (
            text["second"]
            if which == "second"
            else text["sources" if which == "first" else "ask"][n]
        )

    a, b, d = map(material, ("first", "ask", "second"))
    assert [c.digest(x) for x in (a, b)] == [
        results["rows"]["desktop"][k]["first"][f] for f in ("input", "query")
    ]
    first, joined, second = links.read_pair(
        service, a, b, d, text["before"], text["after"]
    )
    row = results["rows"]["desktop"][k]
    if not returned(first, row["first"]):
        assert joined is None and second is None and row["second"] is None
        return dict(transferred=False)
    held = first[0].answer.ink.strip_labels()
    assert links.marks(joined.packet).cells[joined.start : joined.stop] == held.cells
    name = f"desktop/{k}-question.eqg"
    payload = c.check(root / name, files[name]).read_bytes()
    assert joined.packet == payload and c.digest(payload) == row["second"]["query"]
    assert c.digest(d) == row["second"]["input"]
    answer = returned(second, row["second"])
    again = service.read(d, payload)
    assert answer == returned(again, row["reopened"])
    assert second[0].answer == again[0].answer
    return dict(
        transferred=True, marks=len(held), question=c.digest(payload), final=answer
    )


def main(pin):
    t = c.start()
    torch.set_num_threads(1)
    root = SITE / "desk"
    v = c.read(root / "result.json", pin)
    assert v["pin"] == reader.PIN and v["reader"] == reader.KEY and v["verified"]
    f = SITE / "eclipses.json"
    lines = c.read(f, v["bindings"][str(f)])
    c.verify(v["bindings"])
    for name, h in v["files"].items():
        c.check(root / name, h)
    binds = c.pins(
        [
            root / "result.json",
            f,
            "equisymbol/linked_question.py",
            "equisymbol/responsive_page.py",
            "equisymbol/paragraph_reader.py",
            "equisymbol/day/reader.py",
            Path("research/question_desk/replay.py"),
        ]
    )
    begin = perf_counter()
    eye = Reader.load(reader.INDEX, pin=reader.PIN)
    start = perf_counter()
    result = {}
    for k in sorted(v["rows"]["desktop"]):
        lang, mode, kind = k.split("-")
        assert mode in ("print", "type")
        result[k] = replay(eye, root, v, k, lines[lang], ("solar", "lunar").index(kind))
    assert len(result) == 8
    elapsed = perf_counter() - start
    c.verify(binds)
    info = c.cost(t)
    assert int(info["memory.max"]) <= 7 << 30
    print(
        c.save(
            root / "api.json",
            dict(
                browser=pin,
                queries=result,
                load_seconds=start - begin,
                after_restore=elapsed,
                resources=info,
                verified=True,
                bindings=binds,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
