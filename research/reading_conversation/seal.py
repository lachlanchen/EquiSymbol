from collections import Counter
import sys
from zipfile import ZipFile
from equisymbol.document_eye import conversation
from . import emit, study as t
from .study import c

STAGE = "seal"
REPLIES = "replies.gz"


def read(release, story, bank, other):
    images, requests = emit.task(bank, story, other)
    u = story["ordinal"]
    with ZipFile(t.file(release, t.name(u))) as opened:
        source = emit.record(opened, story, other, release["bindings"])
        items = source["results"]
        members = {"records.json"}
        rows = []
        decisions = 0
        for k in t.BRANCHES:
            previous = None
            for j, (question, key) in enumerate(requests):
                addr = "intact/0" if k == "single" and j == 0 else f"{k}/{j}"
                record = items[addr]
                actual = not (k == "single" and j == 0)
                follows = k != "single" and j > 0
                if record is None:
                    assert follows
                    previous = None
                    rows.append(dict(i=u, turn=j, mode=k, unavailable=True))
                    continue
                assert record["follow"] == follows
                assert record["limit"] == 64 and record["route"] == "vision"
                assert (
                    record["page"]["rgb"] == images[k][1]
                    and record["question"]["rgb"] == key
                )
                assert all(
                    record[g]["kind"] == "positioned" for g in ("page", "question")
                )
                if follows:
                    assert (
                        previous
                        and previous["ready"]
                        and record["reused"] == previous["storage"]["branch"] > 0
                    )
                else:
                    assert not record["reused"] or (
                        k == "single"
                        and j >= 2
                        and record["reused"] == record["storage"]["page"]
                    )
                assert record["ready"] == (record["storage"]["branch"] > 0)
                expected = record["positions"] + len(record["answer"]["feedback"]) - 1
                if record["ready"]:
                    assert (
                        record["storage"]["branch"] == expected
                        and record["answer"]["valid"]
                    )
                assert record["number"] == (j + 1 if follows else 1)
                if actual:
                    names = {f: f"{addr}/{f}" for f in conversation.CORE}
                    assert not members.intersection(names.values())
                    decisions += conversation.replay(
                        record, {f: opened.read(n) for f, n in names.items()}
                    )
                    members.update(names.values())
                rows.append(
                    dict(
                        i=u,
                        turn=j,
                        mode=k,
                        unavailable=False,
                        record=record["answer"],
                        reused=record["reused"],
                        continued=record["ready"],
                        files=record["sha256"],
                        visual=key,
                        source=images[k][1],
                        seconds=record["seconds"],
                        positions=record["positions"],
                    )
                )
                previous = record
        assert (
            len(members) == len(opened.namelist()) and set(opened.namelist()) == members
        )
    return rows, decisions


def all_rows(release):
    stories, path, changed = t.panel()
    cases = []
    total = 0
    with ZipFile(path) as bank:
        for i, story in enumerate(stories):
            rows, count = read(release, story, bank, stories[changed[i]])
            cases.extend(rows)
            total += count
    assert len(cases) == release["logical"]
    missing = sum(r["unavailable"] for r in cases)
    assert (
        missing == release["missing"]
        and len(cases) - missing - 100 == release["physical"]
    )
    return stories, cases, total


def main(pin):
    tick, bind = t.begin(STAGE, t.R / "seal.py", t.path("responses"), *emit.FILES)
    release = t.read("responses", pin)
    _, cases, total = all_rows(release)
    files = {REPLIES: c.rows(t.W / REPLIES, cases)}
    assert t.rows(dict(files=files), REPLIES) == cases
    t.issue(
        STAGE,
        tick,
        bind,
        responses=pin,
        files=files,
        physical=release["physical"],
        decisions=total,
        logical=len(cases),
        rejected=5,
        events=dict(
            Counter(r.get("record", {}).get("stop", "unavailable") for r in cases)
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
