"""Compare the complete sequence of actions on exact question images."""

from collections import Counter
from time import perf_counter
import sys
import json
from statistics import median

import numpy as np
import torch

from equisymbol import point_and_read, white_cuts
from equisymbol.visual_dialogue import ink
from research.point_and_read import study as p, write
from .study import D, R, audit, begin, c, stamp, totals

ROOT = "source/question/"
SEED = 20261229


def path(api, raw, mode):
    t = perf_counter()
    response = api.ask(white_cuts.photograph(raw) if mode == "cuts" else raw)
    elapsed = perf_counter() - t
    return response, elapsed


def comparison(r):
    return json.loads(
        json.dumps(
            {k: x for k, x in r.items() if k not in ("clock", "files")}, allow_nan=False
        )
    )


def timing(rows):
    samples = [r for r in rows if r["family"] < 24]
    assert Counter(r["family"] for r in samples) == {i: 16 for i in range(24)}
    groups = np.array(
        [
            [
                sum(r[k] for r in samples if r["family"] == i)
                for k in ("standard_s", "cuts_s")
            ]
            for i in range(24)
        ],
        dtype=np.float64,
    )
    ix = np.random.Generator(np.random.PCG64(SEED)).integers(0, 24, size=(10000, 24))
    paired = groups[ix].sum(axis=1)
    lower, upper = np.percentile(paired[:, 0] / paired[:, 1], [2.5, 97.5])
    return dict(
        n=len(samples),
        families=24,
        seed=SEED,
        draws=len(ix),
        standard_s=float(groups[:, 0].sum()),
        cuts_s=float(groups[:, 1].sum()),
        standard_median=median(r["standard_s"] for r in samples),
        cuts_median=median(r["cuts_s"] for r in samples),
        ratio=float(groups[:, 0].sum() / groups[:, 1].sum()),
        interval=[float(lower), float(upper)],
    )


def main(pin):
    t, b = begin(
        "result",
        [
            R / "requests.py",
            *(p.path(name) for name in ("audit", "result", "sealed", "compact")),
            p.R / "study.py",
            *write.bindings("compact"),
        ],
    )
    a = p.read("audit", pin)
    result = p.read("result", a["result"])
    seal = p.read("sealed", result["sealed"])
    assert seal["verified"] and a["passed"] == result["passed"]
    plan = p.read("reservation", seal["reservation"])
    released = p.read("compact", seal["pins"]["compact"])
    fit = p.read("fit", seal["fit"])
    assert released["reservation"] == seal["reservation"]
    torch.set_num_threads(1)
    api = point_and_read.Quotes(reader=p.m.Reader.load(p.M, pin=fit["package"]))
    warmup = point_and_read.png(ink.snapshot(write.HORSE))
    modes = ("standard", "cuts")
    warm = {m: path(api, warmup, m) for m in modes}
    assert comparison(warm["standard"][0].report) == comparison(warm["cuts"][0].report)
    assert warm["standard"][0].eqg == warm["cuts"][0].eqg
    source = p.W / "compact"
    roster = c.consume(source / "timing.jsonl.gz", released["ledger"])
    stats = []
    tc = perf_counter()
    for j, ((i, side, h), r) in enumerate(zip(write.cases(plan), roster, strict=True)):
        family = plan["cases"][i]["family"]
        tag = f"{i}-{side}"
        assert r["key"] == tag and r["source"] == h and family == j // 16
        raw = c.check(p.BANK / (tag + ".png"), h).read_bytes()
        schedule = (modes if j % 2 == 0 else modes[::-1]) if family < 24 else ("cuts",)
        attempts = {m: path(api, raw, m) for m in schedule}
        # Every comparison and all file reads below are outside the clocks.
        old = c.read(source / tag / "reply.json", r["reply"])
        previous = {
            k: c.check(source / tag / k, d).read_bytes()
            for k, d in old["files"].items()
        }
        src = {k[len(ROOT) :]: v for k, v in previous.items() if k.startswith(ROOT)}
        fresh, seconds = attempts["cuts"]
        new = {k[len(ROOT) :]: v for k, v in fresh.files.items() if k.startswith(ROOT)}
        expected = {k: v for k, v in previous.items() if not k.startswith(ROOT)}
        got = {k: v for k, v in fresh.files.items() if not k.startswith(ROOT)}
        geometry = audit(new, ink.photo(raw))
        before = white_cuts.tape.Stream.unpack(src)
        assert before.render().tobytes() == ink.photo(raw).tobytes()
        exact = expected == got and comparison(old) == comparison(fresh.report)
        std = None
        if "standard" in attempts:
            prev, std = attempts["standard"]
            assert prev.files == previous and comparison(prev.report) == comparison(old)
        stats.append(
            dict(
                key=tag,
                family=family,
                picture=h,
                release=r["reply"],
                schedule=schedule,
                cuts_s=seconds,
                standard_s=std,
                exact=exact,
                answer=old["files"].get("answer.eqg"),
                new_answer=fresh.report["files"].get("answer.eqg"),
                same_files=got == expected,
                same_optical=old["focus"] == comparison(fresh.report)["focus"],
                stop=fresh.stop,
                previous_wire=sum(map(len, src.values())),
                previous_marks=len(before.marks),
                previous_words=before.count,
                **geometry,
            )
        )
        if len(stats) % 64 == 0:
            print("requests", len(stats), round(perf_counter() - tc, 2), flush=True)
    assert len(stats) == 1536 and not torch.cuda.is_initialized()
    ratio = timing(stats)
    n = sum(r["exact"] for r in stats)
    stamp(
        "result",
        t,
        b,
        source_audit=pin,
        ledger=c.rows(D / "requests.jsonl.gz", stats),
        exact=n,
        statuses=dict(Counter(r["stop"] for r in stats)),
        n=len(stats),
        frames=sum(r["same_files"] for r in stats),
        optical=sum(r["same_optical"] for r in stats),
        size=totals(stats),
        first_changed=next((r["key"] for r in stats if not r["exact"]), None),
        timing=ratio,
        warmup_s={k: x[1] for k, x in warm.items()},
        all_cuts_s=sum(x["cuts_s"] for x in stats),
        passed=(n == 1536 and ratio["interval"][0] > 2),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
