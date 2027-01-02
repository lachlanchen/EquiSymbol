"""Second cohort, same original packets. Generate the changed page requests only."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import torch
from equisymbol.full_script.desk import Desk
from equisymbol.phrase_ink import desk as base
from research.column_reading import observe, emit, study as columns
from . import study as s
from .study import c

STREAM = "card-responses.jsonl.gz"
STORE = "card-streams.zip"
CODE = [s.E / "desk.py", s.R / "directory.py", *observe.CODE, columns.R / "emit.py"]


def sources(pin):
    audit = columns.read("audit", pin)
    scores = columns.read("score", audit["score"])
    records = columns.read("outputs", scores["outputs"])
    observed = columns.read("observations", records["observations"])
    return records, observed


def main(score, earlier):
    t, b = s.begin(
        "directory",
        *CODE,
        c.check(s.path("score"), score),
        c.check(columns.path("audit"), earlier),
        gpu=True,
    )
    trial = s.read("score", score)
    cohort = s.read("responses", trial["responses"])
    rec, observed = sources(earlier)
    board = s.previous.earlier.energy.energy()
    start = perf_counter()
    records = []
    counts = Counter()
    keys = set()
    with base.session() as engine:
        unit = Desk(engine)
        assert cohort["alphabet"] == unit.alphabet and rec["parameters"] == unit.update
        torch.cuda.synchronize()
        tick = perf_counter()
        probes = {}

        def work(f):
            with ZipFile(columns.file(observed, observe.PHOTOS)) as src, ZipFile(
                f, "w"
            ) as dst:

                def extra(k):
                    if not k:
                        return 0
                    if k not in probes:
                        probes[k] = unit.extra(emit.action(src, k))
                    return probes[k]

                def save(a):
                    if a is None:
                        return None
                    key = c.digest(a.eqr)
                    if key not in keys:
                        keys.add(key)
                        dst.writestr(ZipInfo(key + ".eqr"), a.eqr)
                    return key

                for i, r in enumerate(columns.rows(rec, emit.OUTPUTS)):
                    if r["reader"] != "page":
                        continue
                    n = extra(r["page"]) + extra(r["q"])
                    if n and r["page"]:
                        before = r["reply"]
                        result = emit.respond(
                            unit,
                            "page",
                            r["mode"],
                            emit.action(src, r["page"]),
                            emit.action(src, r["q"]),
                            save,
                        )
                        counts["processed"] += 1
                        counts["extra_cells"] += n
                        counts["same_reply"] += int(
                            (before["status"], before.get("packet"))
                            == (result["status"], result.get("packet"))
                        )
                        if "trace" in result:
                            assert (
                                result["trace"]["extended"]
                                and sum(result["trace"]["additional"].values()) == n
                            )
                        else:
                            counts["failed"] += 1
                        records.append(
                            dict(
                                index=i,
                                **{k: r[k] for k in ("id", "mode", "page", "q")},
                                query=r["index"],
                                additional=n,
                                after=result,
                            )
                        )
                    else:
                        counts["unaffected"] += 1
                    if i % 180 == 0:
                        print(i, len(records), flush=True)

        files = {STORE: c.install(s.W / STORE, work)}
        torch.cuda.synchronize()
        secs = perf_counter() - tick
    files[STREAM] = c.rows(s.W / STREAM, records)
    assert (
        len(records) == counts["processed"]
        and len(records) + counts["unaffected"] == rec["total"] // 2
    )
    s.finish(
        "directory",
        t,
        b,
        score=score,
        earlier=earlier,
        files=files,
        counts=dict(counts),
        seconds=secs,
        restore_s=tick - start,
        unique=len(keys),
        parameters=rec["parameters"],
        board=board,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
