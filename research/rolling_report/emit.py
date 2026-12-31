"""Serial free conversations. Each arm sees its own history and one picture."""

from collections import Counter
from itertools import permutations
import sys
from time import perf_counter_ns as clock
from zipfile import ZipFile
import torch
from equisymbol import amount_eye as eye, rolling_report as app
from equisymbol.day.desk import Desk
from research.reading_switch import emit as metric
from . import data, study as s
from .study import c

STAGES = tuple(permutations(s.ARM))
ARCHIVE = s.WORK / "streams.zip"


def get_reader(trained, mode):
    fit = trained["models"][mode]
    return eye.Eye.load(s.holds(mode), fit["weights"], mode, fit["policy"]["threshold"])


def bind(z, seen, turn):
    for item in (turn.question, turn.reply.answer):
        if item is not None:
            key = c.digest(item.payload)
            if key not in seen:
                z.writestr(key, item.payload)
                seen.add(key)


def run(image, item, index, arm, writer, reader, z, keys):
    torch.cuda.synchronize()
    before = metric.energy()
    convo = None
    records = []
    for q in item["questions"]:
        start = clock()
        if convo is None:
            convo = app.Session(writer, image, reader)
        answer = convo.ask(q)
        actual = answer.record()
        torch.cuda.synchronize()
        nanos = clock() - start
        bind(z, keys, answer)
        records.append(dict(ns=nanos, **actual))
        assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    after = metric.energy()
    return dict(
        index=index,
        arm=arm,
        source=item["source"],
        before=before,
        after=after,
        joules=metric.money(before, after),
        turns=records,
    )


def main(pin):
    fit = s.read("train", pin)
    roster = data.sources(fit["panel"])
    assert torch.cuda.device_count() == 1
    t, b = s.begin(
        "answers",
        s.file("train"),
        s.file("panel"),
        s.ROOT / "data.py",
        s.ROOT / "emit.py",
        s.CAMERA,
        s.READER,
        "equisymbol/amount_calculation.py",
        "equisymbol/day/desk.py",
        "equisymbol/ink_choice.py",
        "equisymbol/page_auto.py",
        "research/reading_field/fetch.py",
        *metric.assets(),
    )
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    init = clock()
    branches = {k: get_reader(fit, k) for k in s.STOCK}
    loaded = clock()
    desk = Desk.load("8b")
    torch.cuda.synchronize()
    ready = clock()
    print("loaded", round((ready - init) / 1e9, 3), flush=True)
    rows = []
    keys = set()
    duration = Counter()
    full_a = metric.energy()
    with ZipFile(s.PAGES) as pages, ZipFile(ARCHIVE, "x") as z:
        for i, case in enumerate(roster):
            image = pages.read(case["source"])
            assert c.digest(image) == case["source"]
            for mode in STAGES[i % len(STAGES)]:
                record = run(
                    image,
                    case,
                    i,
                    mode,
                    desk.core.companion,
                    branches.get(mode),
                    z,
                    keys,
                )
                rows.append(record)
                duration[mode] += sum(x["ns"] for x in record["turns"])
            print(i + 1, len(rows), torch.cuda.max_memory_allocated(), flush=True)
    full_b = metric.energy()
    assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    s.end(
        "answers",
        t,
        b,
        fit=pin,
        model=desk.about(),
        panel=fit["panel"],
        n=len(rows),
        keys=len(keys),
        answers=c.rows(s.ledger("replies"), rows),
        streams=c.sha(ARCHIVE),
        restore_ns=ready - loaded,
        calculator_restore_ns=loaded - init,
        request_ns=duration,
        board=torch.cuda.get_device_name(),
        before=full_a,
        after=full_b,
        joules=metric.money(full_a, full_b),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
