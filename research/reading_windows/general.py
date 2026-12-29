"""Keep the source count distinct from the general writer's raw tape hash.

The first invocation stopped at the first archive key collision, before
persisting a record. Retry the complete common schedule with a disjoint key.
"""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZIP_DEFLATED, ZipFile
import torch
from . import emit as e
from .study import c
from . import study as s


def store(info, result):
    if not result["failure"]:
        assert isinstance(info["marks"], int) and isinstance(result["marks"], str)
        result["raw_marks"] = result.pop("marks")
    assert not set(info) & set(result)
    return dict(info, **result)


def main(pictures_sha, arm):
    assert arm == "general" and e.labels(arm) == ("new",)
    label = "new"
    stage = e.name(arm)
    t, b = s.begin(
        stage, *e.inputs(), s.R / "general.py", s.A / "collision.json", gpu=True
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    book = s.read("pictures", pictures_sha)
    cal = s.read("calibrate", book["calibrate"])
    s.file(cal, "release.json")
    start = s.energy.energy()
    began = perf_counter()
    engine, meta = e.parameters(arm, cal)
    torch.cuda.synchronize()
    restore = perf_counter() - began
    initial = e.warm(arm, engine)
    data, archive = e.files(arm, label)
    counter = Counter()
    seen = set()
    rows = []
    tick = perf_counter()

    def visit(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for info, paper, question in e.requests(book, arm, label):
                result, output = e.submit(
                    arm, engine, paper, question, info["language"]
                )
                e.prior.packet(arm, z, seen, paper, result, output)
                rows.append(store(info, result))
                state = "failed" if result["failure"] else "returned"
                counter[
                    "/".join((info["kind"], info["language"], info["view"], state))
                ] += 1
                if len(rows) % 32 == 0:
                    print(
                        arm,
                        label,
                        len(rows),
                        round(perf_counter() - tick, 2),
                        flush=True,
                    )
            assert len(rows) == e.size(book, arm, label)

    packed = c.install(s.W / archive, visit)
    stored = {archive: packed, data: c.rows(s.W / data, rows)}
    stats = dict(
        n=len(rows),
        packets=len(seen),
        summary=counter,
        elapsed=sum(r["elapsed"] for r in rows),
    )
    s.finish(
        stage,
        t,
        b,
        board=start,
        pictures=pictures_sha,
        arm=arm,
        restore=restore,
        initial=initial,
        system=meta,
        batches={label: stats},
        files=stored,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
