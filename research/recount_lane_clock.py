"""Read back the original completed CPU sweeps after tuple-to-list JSON conversion."""

import sys
from statistics import median
from time import perf_counter
from research import time_stream_lanes as timing
from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from pathlib import Path

JOURNAL = "8aa33b6f9fccc1a22753cdad024f582e4878bd2352fd62990a453355170feb1f"
PROGRAM = "416b07081aeec246fc4f8d4835db5692dc6eb66a52641f99245cbc6622ab4c61"
OWNER = "8ac40ca1162249e1a6a09863ee1fc416"


def recover(freeze, result):
    start = perf_counter()
    cg = cpu()
    out = timing.run.HOME / "cpu.json"
    if not __debug__ or out.exists():
        raise FileExistsError(out)
    path = timing.run.DEST / "cpu.jsonl.gz"
    assert sha(path) == JOURNAL
    rows = list(load_rows(path, JOURNAL))
    _, panel = timing.inputs(freeze, result)
    expected = [(a, r) for r in range(9) for a in timing.ARMS[r % 4 :] + timing.ARMS[: r % 4]]
    stats = {}
    calls = {}
    for row, (arm, r) in zip(rows, expected, strict=True):
        assert row["arm"] == arm and row["sweep"] == r and 0 < row["seconds"] < 1800
        outputs = row["outputs"]
        assert calls.setdefault(arm, outputs) == outputs
        matched = 0
        for item, (_, _, original) in zip(outputs, panel, strict=True):
            ref = original["answers"][arm.split("/")[0]]["returns"][4 if "/" in arm else 0]
            assert len(item) == 4 and len(bytes.fromhex(item[3])) == 32
            matched += int(item[:3] == [ref["left"], ref["right"], ref["sha256"]])
        assert matched == row["matched"]
        if r:
            stats.setdefault(arm, dict(times=[], matched=matched))["times"].append(row["seconds"])
    for value in stats.values():
        assert len(value["times"]) == 8
        value["ms"] = 1000 * median(value["times"]) / len(panel)
    ratio = stats["lanes"]["ms"] / stats["more"]["ms"]
    code = Path("research/time_stream_lanes.py")
    # Only the in-memory journal representation has changed.
    assert sha(code) != PROGRAM
    from hashlib import sha256
    import re

    raw, n = re.subn(
        rb"journals.append\(\s*dict\(\s*arm=a,\s*sweep=r,\s*seconds=seconds,\s*outputs=\[list\(item\) for item in result\],\s*matched=comparable,\s*\)\s*\)",
        b"journals.append(dict(arm=a, sweep=r, seconds=seconds, outputs=result, matched=comparable))",
        code.read_bytes(),
    )
    assert n == 1 and sha256(raw).hexdigest() == PROGRAM
    write(
        out,
        dict(
            hardware="cpu",
            freeze=freeze,
            result=result,
            program=PROGRAM,
            runtime=sha("radial/quote_lanes.py"),
            journal=JOURNAL,
            ratio=ratio,
            eligible=ratio <= 1.1,
            statistics=stats,
            rows=len(panel),
            passes=len(rows),
            cells=sum(len(q) + len(p) for q, p, _ in panel),
            board=[None, None],
            recovery=dict(
                reason="Original post-write assertion compared Python tuples to JSON lists. All original timings retained.",
                program=sha(__file__),
                cost=receipt(cg, start),
            ),
            cost=dict(
                invocation=OWNER,
                exit=1,
                cpu=126.826434,
                seconds=130.749677,
                memory_peak=5368709120,
                swap_peak=0,
            ),
        ),
    )
    print(sha(out), ratio, flush=True)


if __name__ == "__main__":
    recover(*sys.argv[1:])
