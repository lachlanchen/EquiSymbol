"""Profile the original end-to-end decisions on training pictures only."""

from __future__ import annotations
from collections import Counter
import cProfile
from pathlib import Path
from time import perf_counter
import pstats
import sys
from statistics import median

import torch
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import fit as f
from .fit import c, train, emit


def open_profiles():
    seen = Counter()
    ask = []
    printer = {k: c.sources.printing.Print(k) for k in c.sources.LANG}
    for r in c.project.rows("train", c.read(c.sources.OUT)):
        k = r["language"]
        if seen[k] >= 32:
            continue
        image = printer[k].print(r["passage"])[0]
        raw = c.encode(image, "clean")
        ask.append((k, raw, r["question"]))
        seen[k] += 1
        if len(ask) == 64:
            break
    assert seen == Counter(en=32, zh=32)
    return ask


def setup():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def examine(profiler):
    stats = pstats.Stats(profiler)
    records = []
    for (file, line, name), (calls, _, selftime, whole, _) in stats.stats.items():
        if file == "~":
            if "built-in" in name and ("0x" in name or "/" in name):
                continue
            label = name
        else:
            label = Path(file).name + ":" + str(line) + " " + name
        records.append(
            (label, calls, round(selftime * 1000, 4), round(whole * 1000, 4))
        )
    return {
        name: sorted(records, key=lambda r: -r[i])[:60]
        for name, i in (("total", 3), ("own", 2))
    }


def main(pin):
    t = perf_counter()
    root = c.bounds(20, True)
    dest = f.OUT / "profile.json"
    if dest.exists():
        raise FileExistsError(dest)
    f.release(pin)
    binding = emit.bindings(f.PRIOR, f.SCALE)
    book = train.release(f.SCALE)
    original = open_profiles()
    with job(0.94) as work:
        start = energy(work.gpus)
        setup()
        model, config = emit.install("reader", f.SCALE, book, work.device)

        def probe():
            results = []
            for lang, raw, q in original:
                a, _ = emit.timed("reader", model, raw, q, lang, book["rules"])
                results.append((lang, a["elapsed"], a["failure"]))
            return results

        probe()
        timers = probe()
        profile = cProfile.Profile()
        profile.enable()
        observed = probe()
        profile.disable()
        assert [x[2] for x in timers] == [x[2] for x in observed]
        summary = examine(profile)
        cost = train.usage(root, t, work, start)
    assert binding == emit.bindings(f.PRIOR, f.SCALE)
    totals = {}
    for lang in c.sources.LANG:
        rows = [x[1] for x in timers if x[0] == lang]
        totals[lang] = dict(
            n=len(rows),
            median=median(rows),
            total=sum(rows),
            failures=sum(1 for k, _, err in timers if k == lang and err),
        )
    c.write(
        dest,
        dict(
            fit=pin,
            bindings=binding,
            code=f.sha(__file__),
            totals=totals,
            distribution=summary,
            cost=cost,
            config=config,
        ),
    )
    print(totals, f.sha(dest), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
