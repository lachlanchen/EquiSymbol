"""Replay the selected answer streams before opening any new answer key."""

from contextlib import ExitStack
from zipfile import ZipFile
import sys
from research.reading_glance import seal as visible
from research.reading_library.write import CORE
from . import study as u, votes, write
from .study import c, p, d

STAGE = "seal"
ROWS = "replies.gz"


def decode(bank, rgb, reply, ink):
    item = reply["item"]
    r = item["record"]
    assert item["source"] == r["view"] == rgb and r["question"] == ink
    assert r["budget"] == 2560 and r["writer"] == "ink"
    assets = {k: bank.read(reply["path"] + k) for k in CORE}
    steps = visible.replay(r, assets)
    return r["answer"], steps


def check_addresses(rows, sources):
    assert len(rows) == len(sources) == 184
    for i, (r, s) in enumerate(zip(rows, sources, strict=True)):
        assert (
            r["i"] == s["i"] == i and r["row"] == s["row"] and r["group"] == s["group"]
        )
        assert r["ink"] == s["ink"] and r["top"] == s["top"]
        assert set(r["results"]) == set(u.ARMS)
        assert r["results"]["first"]["page"] == s["top"][0]
        assert all(a["page"] in s["top"] for a in r["results"].values())


def verify(release):
    v, packets, prior, a, b = write.inputs(
        release["votes"], release["books"], release["reports"]
    )
    cases = packets[0]
    rows = u.rows(release, write.LEDGER)
    sealed = []
    bytes_new = set()
    steps = actual = reused = 0
    with ExitStack() as pool:
        bank = pool.enter_context(ZipFile(u.file(release, write.INK)))
        books = pool.enter_context(ZipFile(p.file(a, write.books.INK)))
        for i, (t, entry) in enumerate(zip(rows, cases, strict=True)):
            assert t["i"] == i
            packet = votes.pack(v, cases, i)
            images = {r["page"]: r["rgb"] for r in packet["rows"]}
            assert set(t["rows"]) == {images[j] for j in packet["choice"].values()}
            if i >= 72:
                original = pool.enter_context(
                    ZipFile(d.file(b, write.reports.name(entry["group"])))
                )
            else:
                original = books
            answers = {}
            for rgb, item in t["rows"].items():
                saved = item["saved"]
                assert saved == (rgb in prior[i])
                if saved:
                    assert item == dict(saved=True, **prior[i][rgb])
                else:
                    index = item["item"]["page"]
                    assert images[index] == rgb and item["path"] == f"{i}/{index}/"
                    names = {item["path"] + k for k in CORE}
                    assert not names.intersection(bytes_new)
                    bytes_new.update(names)
                answer, n = decode(original if saved else bank, rgb, item, entry["ink"])
                steps += n
                actual += 1
                reused += int(saved)
                answers[rgb] = dict(reply=answer, rgb=rgb, saved=saved)
            results = {
                k: dict(page=j, **answers[images[j]])
                for k, j in packet["choice"].items()
            }
            assert results["first"]["saved"]
            sealed.append(
                dict(
                    i=i,
                    row=entry["row"],
                    kind=entry["kind"],
                    group=entry["group"],
                    ink=entry["ink"],
                    top=entry["top"],
                    results=results,
                )
            )
        assert len(bank.namelist()) == len(bytes_new) and bytes_new == set(
            bank.namelist()
        )
    assert actual == release["actual"] and reused == release["reused"]
    check_addresses(sealed, cases)
    return sealed, dict(
        new_files=len(bytes_new),
        unique=actual,
        reused=reused,
        steps=steps,
        logical=len(sealed) * len(u.ARMS),
    )


def main(pin):
    t, b = u.begin(STAGE, *write.FILES, u.R / "seal.py", u.path("write"))
    release = u.read("write", pin)
    rows, checks = verify(release)
    files = {ROWS: c.rows(u.W / ROWS, rows)}
    assert rows == u.rows(dict(files=files), ROWS)
    u.publish(STAGE, t, b, write=pin, files=files, **checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
