"""Parity of restored CPU visual questions against complete 4090 D packets.
Re-read the recognized page and both questions with only their anonymous ink.
"""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile
import sys
import torch
from . import study as s, grade, seal, emit, select
from .study import c


def same(surface, other):
    keys = (
        "page",
        "cuts",
        "query_cuts",
        "question",
        "answer",
        "original",
        "boxes",
        "start",
        "end",
        "word",
        "turn",
        "previous",
    )
    return [k for k in keys if surface.get(k) != other.get(k)]


def subset(roster):
    wanted = {}
    for k in select.COLLECTIONS:
        ids = [v["id"] for v in roster if v["corpus"] == k]
        assert len(ids) >= 6
        wanted.update(dict.fromkeys(ids[:6], k))
    return wanted


def selected(check):
    result = s.read("result", check["result"])
    receipt, reply, _, source = grade.join(result["seal"])
    wanted = subset(source["cases"])
    feed, _ = emit.request_set(receipt["render"])
    for case, expect in zip(feed, s.rows(reply, emit.LOG), strict=True):
        if case[0]["id"] in wanted and case[2] in ("stream", "typed", "clean"):
            yield case, expect


def main(pin):
    check = s.read("check", pin)
    assert check["verified"]
    result = s.read("result", check["result"])
    seal_doc, reply, _, _ = grade.join(result["seal"])
    t, b = s.begin(
        "delivery",
        s.R / "delivery.py",
        s.R / "grade.py",
        s.R / "seal.py",
        *emit.bindings(seal_doc["render"]),
        c.check(s.path("check"), pin),
    )
    torch.set_num_threads(1)
    clock = perf_counter()
    _, reader = emit.native("cpu")
    load = perf_counter() - clock
    counts = Counter()
    cases = []
    bank = seal.bank()
    with ZipFile(s.file(reply, emit.MEDIA)) as z:
        for request, expected in selected(check):
            data = {}

            def add(x, small=False):
                code = c.digest(x)
                data[code] = x
                return code

            test = emit.run_case(reader, *request, add, lambda: None)
            assert (
                test["source"] == expected["source"]
                and test["questions"] == expected["questions"]
            )

            class Memory:
                def read(self, key):
                    return data[key]

            verify = seal.Packets(Memory())
            verify.run(request, test, bank)
            diff = []
            echo = None
            for event, gpu in zip(test["events"], expected["events"], strict=True):
                changed = same(event, gpu)
                ok = event["stop"] == gpu["stop"] == "complete"
                counts["total"] += 1
                if ok:
                    counts["returned"] += 1
                if ok and not changed:
                    for label in ("answer", "original", "question", "page"):
                        for key in ("sha", "image"):
                            if key in event[label]:
                                address = event[label][key]
                                assert data[address] == z.read(address)
                    counts["identical"] += 1
                if event["stop"] == "complete":
                    if echo is None:
                        echo = reader.open(data[event["page"]["sha"]])
                    copied = echo.ask(data[event["question"]["sha"]]).output
                    assert (
                        copied.word == event["word"]
                        and copied.left == event["start"]
                        and copied.right == event["end"]
                    )
                    assert copied.packets()[1].payload == data[event["answer"]["sha"]]
                    counts["packet"] += 1
                diff.append(
                    dict(
                        delta=changed,
                        absolute=abs(event["probability"] - gpu["probability"])
                        if ok
                        else None,
                        returned=ok,
                        seconds=event["seconds"],
                    )
                )
            cases.append(
                {
                    k: test[k]
                    for k in ("position", "view", "arm", "open_seconds", "seconds")
                }
                | dict(results=diff)
            )
    assert len(cases) == 60 and counts["total"] == 120
    s.finish(
        "delivery",
        t,
        b,
        check=pin,
        identical=counts["total"] == counts["identical"],
        qualifies=check["qualifies"],
        counts=counts,
        records=cases,
        restore=load,
    )
    print(counts, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
