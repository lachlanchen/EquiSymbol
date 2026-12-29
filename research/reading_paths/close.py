"""Seal the first 321 writes from disk. No task keys, inference or regenerated outputs."""

import math
import sys
from collections import defaultdict

from equisymbol.document_eye import library, pages
from . import study as p, score, write
from .study import c, b, ed

FILES = {
    write.INK: "ec2e22f9962a32e97c03316ba262ec37424ebe9eed56319bf5c49b6fa963c858",
    write.LEDGER: "8691057dbd19c0d305bc59de1fc73c4bdff42cc31092874b5d99fff26c6fbc81",
}
UNIT = dict(
    invocation="e0898f92ea6249eaa39cdab19b8bf1e0",
    result="exit-code",
    exit=1,
    origin_commit="69d1a465b2258b144bf30fac299fa4559407a593",
    writer="2e2e97c7afd697ff2469875a29708a1eedd7dfce1f944e8ec68010075ec0c9e1",
    log="e7f162a2ae50916adf7800d8283a2c499737263d3503d9103caed197ca42e7db",
    wall_s=(9868640271611 - 9867950077264) / 1e6,
    cpu_s=659448826000 / 1e9,
    memory_peak=10440753152,
    swap_peak=0,
    memory_max=20 << 30,
    swap_max=0,
)


def main(pin):
    stage = write.STAGE
    t, bind = p.begin(
        stage,
        *write.SHARED,
        *write.COMPANION,
        *write.package.contract(),
        p.R / "close.py",
        p.R / "score.py",
        b.R / "book_result.py",
    )
    old = (
        (p.R / "write.py")
        .read_text()
        .replace("c.orjson.loads(c.orjson.dumps(rows))", "rows")
    )
    assert c.digest(old) == UNIT["writer"]
    log = c.check(c.HOME / "equisymbol-path-ink-29.log", UNIT["log"]).read_text()
    assert (
        "72 questions 321 calls" in log
        and "LEDGER) == rows" in log
        and log.rstrip().endswith("AssertionError")
    )
    data = dict(
        parity=pin, rank=c.sha(p.path("rank")), files=FILES, actual=321, logical=720
    )
    frozen, replies, audit = score.replay(data)
    assert len(replies) == 72
    rows = p.rows(data, write.LEDGER)
    base = b.read("books", p.BOOKS)
    assert base["reader"] == frozen["observer"]
    wanted = defaultdict(dict)
    all_times = []
    for row in rows:
        for a in row["addresses"].values():
            k = a["edition"]
            n = a["page"]
            v = row["physical"][a["identity"]]
            assert v["path"] == f'{row["i"]}/{ed.ALL.index(k)}/{n}/'
            assert v["item"]["page"] == n
            wanted[k][n] = a["identity"]
        for v in row["physical"].values():
            s = v["item"]["seconds"]
            assert math.isfinite(s) and s > 0
            all_times.append(v["item"])
    assert len(all_times) == data["actual"] and set(wanted) == set(p.ALL)
    for k, expected in wanted.items():
        src = ed.book(k)
        c.check(src, base["volumes"][k]["source"])
        with library.pdf(library.source(src)) as pdf:
            for n, identity in expected.items():
                assert pages.identity(library.render(pdf, n - 1)) == identity
    # Answer boundaries are tuples in memory and arrays in the archive.
    sample = all_times[0]["record"]["answer"]
    nested = dict(sample, boundaries=list(map(tuple, sample["boundaries"])))
    assert nested != sample and c.orjson.loads(c.orjson.dumps(nested)) == sample
    assert c.orjson.loads(c.orjson.dumps(rows)) == rows
    p.publish(
        stage,
        t,
        bind,
        **data,
        arms=write.ARMS,
        model=None,
        load_s=None,
        restore_s=None,
        emission=write.v.timing(all_times),
        measured=None,
        writer_exit=UNIT,
        verified=audit,
        unique_pages=sum(map(len, wanted.values())),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
