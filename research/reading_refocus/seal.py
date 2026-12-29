"""Check the closed roster and invert every delivered packet and rectangle."""

from collections import Counter
from zipfile import ZipFile
import sys

from research.press_test import seal as old
from . import write
from . import study as s
from .study import c


def closed(pin):
    saved = s.read("write", pin)
    assert saved["source"] == s.QUESTIONS and saved["articles"] == 96
    assert set(saved["models"]) == set(s.TRAINED)
    write.trained([saved["models"][k] for k in s.TRAINED])
    assert s.condition(saved["decision"]["review"]) == saved["decision"]
    return saved


def valid(page, called, files):
    assert called["frame"] >= 0 and called["seconds"] > 0
    assert set(files) == set(called["hashes"])
    if called["model"] is not None:
        assert 0 <= called["model"] <= called["seconds"]
        assert called["delivery"] >= 0
        assert called["delivery"] + called["model"] <= called["seconds"] + 1e-11
    assert all(
        0 <= x < r <= page.width and 0 <= y < b <= page.height
        for x, y, r, b in called["source"]
    )
    if not called["complete"]:
        assert called["status"] != "complete" and not files and not called["boxes"]
        assert not called["answer_boxes"] and called["interval"] is None
        return 0
    assert set(files) == {"answer.eqg", "answer.png"}
    assert called["stop"] == called["status"] == "complete"
    lo, hi = called["interval"]
    assert 0 <= lo < hi <= len(called["source"]) and hi - lo <= 128
    assert called["boxes"] == called["source"][lo:hi]
    rendered = old.output(files, called)
    assert old.print_run.recover(page, called["boxes"]) == rendered.ink
    assert len(rendered.ink.cells) == hi - lo == len(called["answer_boxes"])
    return hi - lo


def main(pin):
    t, b = s.begin("seal", s.R / "seal.py", s.path("write"), s.cmrc.s.R / "seal.py")
    saved = closed(pin)
    counts = Counter()
    names = set()
    calls = 0
    status = Counter()
    trace = c.consume(s.W / "responses.gz", saved["files"]["responses.gz"])
    with s.cmrc.edition() as q:
        data, items = q.inputs(s.QUESTIONS)
        path = s.asset(saved, "packets.zip")
        with q.archive(data, "media.zip") as sources, ZipFile(path) as tape:
            i = 0
            for row in items:
                for question in row["questions"]:
                    for form in s.FORMS:
                        page = old.open_image(q.take(sources, row["media"][form]))
                        for arm in write.cycle(i):
                            call = next(trace)
                            calls += 1
                            for k, v in write.address(row, question, arm, form).items():
                                assert call[k] == v
                            assert call["files"] == call["hashes"]
                            files = {
                                k: q.take(tape, name)
                                for k, name in call["files"].items()
                            }
                            n = valid(page, call, files)
                            counts["marks"] += n
                            counts["completed"] += int(n > 0)
                            names.update(call["files"].values())
                            status[arm, call["status"]] += 1
                        i += 1
            assert set(tape.namelist()) == names
            assert len(tape.namelist()) == len(names) == saved["entries"]
    assert next(trace, None) is None and calls == saved["calls"] == 4032
    assert status == Counter(
        {(k, t): v for k, d in saved["statuses"].items() for t, v in d.items()}
    )
    s.publish(
        "seal",
        t,
        b,
        verified=True,
        write=pin,
        source=s.QUESTIONS,
        calls=calls,
        files=saved["files"],
        entries=len(names),
        **counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
