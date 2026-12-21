"""Independent terminal counts and uncertainty from raw returned glyphs."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import sys
from zipfile import ZipFile
import numpy as np

from equisymbol.visual_dialogue import volume
from research.visible_subject import audit as control, recount as native
from . import study as s
from .study import c


def score(z, body, correct, ref):
    who = None
    if body["packet"]:
        [who] = native.read(z, body["packet"]).characters
    actual = []
    if body["reply"] is not None:
        packet = native.read(z, body["reply"]["payload"])
        actual = [g.digest for g in packet.ink.cells]
        assert body["reply"]["marks"] == actual and body["reply"]["stop"] == "stop"
    same = who == ref["title"]
    ok = same and (
        (actual == correct and bool(actual))
        if ref["present"]
        else (body["status"] == "missing" and body["reply"] is None)
    )
    return same, ok, bool(actual)


def check(panel, perf, reps):
    n = len(panel)
    dist = np.random.Generator(np.random.PCG64(1200423)).integers(0, n, (reps, n))
    number = 0
    for lang in ("en", "zh", "all"):
        batches = []
        for i in range(n):
            parts = [x for x in panel[i] if lang == "all" or x["language"] == lang]
            assert len(parts) == (8 if lang == "all" else 4)
            batches.extend(parts)
        for scope, label, index in (
            (True, "available", 1),
            (True, "present_names", 0),
            (False, "missing_names", 0),
            (False, "false_illustrations", 2),
            (False, "declines", 1),
            (None, "accuracy", 1),
            (None, "perfect", 1),
        ):
            subset = [x for x in batches if scope is None or x["present"] == scope]

            def axis(arm):
                raw = np.array([x[arm][index] for x in subset], np.int32).reshape(n, -1)
                return raw.min(1, keepdims=True) if label == "perfect" else raw

            y = axis("joint")
            for tag in ("joint", "deferred", "local"):
                x = axis(tag)
                cur = perf[tag][lang][label]
                assert (
                    x.size == cur["n"]
                    and x.sum() == cur["count"]
                    and y.sum() == cur["joint"]
                )
                assert np.sum(x > y) == cur["gains"] and np.sum(x < y) == cur["losses"]
                delta = (x - y).sum(axis=1)
                ci = np.percentile(delta[dist].sum(axis=1) / x.size, [2.5, 97.5])
                assert np.max(np.abs(ci - cur["interval"])) < 1e-12
                assert (
                    abs(x.mean() - cur["rate"]) < 1e-12
                    and abs((x - y).mean() - cur["difference"]) < 1e-12
                )
                number += 1
    return number


def time_check(sums, clock, reps):
    timed = len(sums)
    assert clock["matched"] == 128 and timed == clock["pairs"]
    b = np.array([sums[k] for k in sorted(sums)])
    drawn = np.random.Generator(np.random.PCG64(1200423)).integers(
        0, timed, (reps, timed)
    )
    for j, k in enumerate(("joint", "deferred", "local")):
        intervals = np.percentile(
            b[:, 0][drawn].sum(1) / b[:, j][drawn].sum(1), [2.5, 97.5]
        )
        assert abs(b[:, j].sum() - clock[k]["seconds"]) < 1e-8
        assert np.max(np.abs(intervals - clock[k]["interval"])) < 1e-9
        assert abs(b[:, 0].sum() / b[:, j].sum() - clock[k]["ratio"]) < 1e-9


def main(pin):
    t = s.begin("recount")
    root, b = s.load("result", pin)
    bound = b | c.pins([s.R / "recount.py", "research/visible_subject/recount.py"])
    sealed, _ = s.load("verified", root["verified"])
    _, release, _, src, _, _, _ = s.inputs(sealed["verification"])
    terminal, _ = s.original.load("recount", root["verdict"])
    assessed, _ = s.original.load("result", terminal["result"])
    anchor = {
        q["id"]: q["grades"]["joint"]
        for q in c.consume(
            s.original.POST / "grades.jsonl.gz", assessed["files"]["grades.jsonl.gz"]
        )
    }
    refs = {
        q["id"]: q
        for q in c.consume(
            s.original.FRAMES / "references.jsonl.gz",
            src["files"]["references.jsonl.gz"],
        )
    }
    present = c.consume(s.HOME / "compared.jsonl.gz", root["ledger"])
    responses, _, streams = control.files(release)
    raw_general = c.consume(responses, release["files"][responses.name])
    x, _ = s.load("local", sealed["local"])
    y, _ = s.load("deferred", sealed["deferred"])
    local, cpu = s.records("local", x)
    deferred, gpu = s.records("deferred", y)
    panel = defaultdict(list)
    clock = defaultdict(lambda: np.zeros(3))
    heads = {}
    n = 0
    times = 0
    saved = Counter()
    with ExitStack() as stack:
        book = stack.enter_context(volume.library())
        packets = {
            k: stack.enter_context(ZipFile(p))
            for k, p in (("joint", streams), ("local", cpu), ("deferred", gpu))
        }
        for leaf, base, small, large in zip(
            present, raw_general, local, deferred, strict=True
        ):
            assert (
                small["id"] == large["id"] == leaf["id"] == base["id"]
                and small["index"] == large["index"] == n
            )
            n += 1
            ref = refs.pop(leaf["id"])
            i = ref["ordinal"]
            head = ref["title"]
            if head not in heads:
                if ref["present"]:
                    entry = book.lookup(head)
                    table, _ = volume.table(book, entry)
                    cells = {r.field: r.ink.digest for r in table.rows}
                    heads[head] = [cells[k] for k in volume.STAGES if k in cells]
                    assert len(heads[head]) >= 3
                else:
                    heads[head] = []
            correct = heads[head][::-1] if ref["reverse"] else heads[head]
            mode = base["arms"]["joint"]
            [first] = [q for q in base["pages"] if q["name"] == mode["name"]]
            result = dict(language=ref["language"], present=ref["present"])
            for arm, record in [
                ("joint", first),
                ("local", small["arms"]["local"]),
                ("deferred", large["arms"]["deferred"]),
            ]:
                score_tuple = score(packets[arm], record, correct, ref)
                result[arm] = score_tuple
                a = leaf["arms"][arm]
                assert score_tuple == (a["name"], a["correct"], a["illustrated"])
            old = anchor.pop(leaf["id"])
            assert result["joint"] == (
                old["name"],
                old["complete"] or old["named_decline"],
                old["illustrated"],
            )
            panel[i].append(result)
            if not large["arms"]["deferred"]["general"]:
                saved["total"] += 1
                saved["present" if ref["present"] else "missing"] += 1
            if n <= 128:
                times += 1
                clock[i] += np.array(
                    [
                        large["arms"]["joint"]["seconds"],
                        large["arms"]["deferred"]["seconds"],
                        small["arms"]["local"]["seconds"],
                    ]
                )
                if not large["arms"]["deferred"]["general"]:
                    saved["sample"] += 1
    assert (
        not refs
        and not anchor
        and n == root["total"]
        and len(heads) == 2 * root["pairs"]
        and times == 128
    )
    assert root["draws"] == 10000 and saved["sample"] == root["timing"]["calls_saved"]
    assert n - saved["total"] == root["checks"]["deferred"]["language_calls"]
    intervals = check(panel, root["performance"], 10000)
    time_check(clock, root["timing"], 10000)
    assert root["models"]["params"]["local"] == sum(x["model"]["components"].values())
    assert root["models"]["params"]["joint"] == sum(y["model"]["components"].values())
    s.publish(
        "recount",
        t,
        bound,
        result=pin,
        total=n,
        complete_pairs=len(panel),
        readings=n * 3,
        intervals=intervals,
        calls_saved=dict(saved),
        timed_groups=len(clock),
        time_intervals=3,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
