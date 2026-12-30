"""Verify every chosen address against its photographed question and final traces."""

from collections import Counter
from contextlib import ExitStack
from zipfile import ZipFile
import sys

from research.reading_evidence import study as u, seal as previous, write as prior
from research.reading_library.write import CORE
from . import write, study as s
from .study import p, d, c

STAGE = "seal"
ROWS = "replies.gz"


def verify(release):
    _, packs, expected, a, b, orders, old = write.inputs(release["order"])
    entries = s.rows(release, write.LEDGER)
    assert len(entries) == len(expected) == len(orders) == 184
    sources = Counter()
    steps = 0
    files = set()
    verified = []
    with ExitStack() as pool:
        books = pool.enter_context(ZipFile(p.file(a, prior.books.INK)))
        compare = pool.enter_context(ZipFile(u.file(old, prior.INK)))
        extra = pool.enter_context(ZipFile(s.file(release, write.INK)))
        for i, (address, request, template, q) in enumerate(
            zip(orders, entries, expected, packs[0], strict=True)
        ):
            assert i == q["i"] == address["i"] == request["i"] == template["i"]
            assert q["ink"] == address["ink"] == request["ink"]
            assert (
                set(request["rows"])
                == set(template["rows"])
                == set(address["images"].values())
            )
            choices = {}
            with ExitStack() as transient:
                origin = (
                    books
                    if i < 72
                    else transient.enter_context(
                        ZipFile(d.file(b, prior.reports.name(q["group"])))
                    )
                )
                for rgb, it in request["rows"].items():
                    role = it["source"]
                    data = it["data"]
                    if role == "extra":
                        assert dict(it, data=None) == template["rows"][rgb]
                        assert (
                            it["page"] == data["item"]["page"]
                            and data["path"] == f'{i}/{it["page"]}/'
                        )
                        keys = {data["path"] + k for k in CORE}
                        assert keys.isdisjoint(files)
                        files.update(keys)
                    else:
                        assert it == template["rows"][rgb]
                    bank = {"original": origin, "compare": compare, "extra": extra}[
                        role
                    ]
                    answer, n = previous.decode(bank, rgb, data, q["ink"])
                    steps += n
                    sources[role] += 1
                    choices[rgb] = dict(reply=answer, rgb=rgb, source=role)
            results = {
                k: dict(page=j, **choices[address["images"][k]])
                for k, j in address["choice"].items()
            }
            assert set(results) == set(s.ARMS)
            verified.append(
                dict(
                    i=i,
                    row=q["row"],
                    group=q["group"],
                    kind=q["kind"],
                    ink=q["ink"],
                    top=q["top"],
                    results=results,
                )
            )
        assert files == set(extra.namelist()) and len(files) == len(extra.namelist())
    assert (
        sum(sources.values()) == release["unique"]
        and sources["extra"] == release["new"]["n"]
    )
    return verified, dict(
        sources=dict(sources),
        steps=steps,
        unique=sum(sources.values()),
        logical=len(verified) * 4,
    )


def main(pin):
    start, links = s.begin(
        STAGE, *write.FILES, u.R / "seal.py", s.R / "seal.py", s.path("write")
    )
    job = s.read("write", pin)
    results, facts = verify(job)
    s.publish(
        STAGE,
        start,
        links,
        write=pin,
        order=job["order"],
        files={ROWS: c.rows(s.W / ROWS, results)},
        **facts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
