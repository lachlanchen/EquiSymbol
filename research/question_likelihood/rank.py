"""Read visual questions at fixed length with and without image support."""

from collections import Counter
import sys
from time import monotonic

import numpy as np

from research.glyph_concordance import study as notes
from research.glyph_concordance.rank import pages, records, items
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue.question_likelihood import Language, Volume
from . import study as s

OPTIONS = {
    "hybrid": {},
    "single": {"size": 1},
    "unigram": {"context": False},
    "likelihood": {"image": False},
}
MODES = tuple(OPTIONS)


def main(pin):
    t = s.begin("rank")
    fit = s.read("fit", pin)
    clock = monotonic()
    model = Language.load(c.check(s.STATE, fit["model"]))
    load_s = monotonic() - clock
    data = notes.read("channels", s.CHANNELS)
    x = items(data)
    ledger = records()
    groups = pages(ledger)
    rows = []
    measures = {}
    for name, which in groups.items():
        assert all(x[i, j]["library"] == name for i in which for j in (-1, 0, 1))
        clock = monotonic()
        volume = Volume(model, (x[i, -1]["keys"] for i in which))
        times = Counter(index=monotonic() - clock)
        gains = {mode: [] for mode in MODES}
        for i in which:
            for j in (0, 1):
                prior = ledger[i, j]["adjusted"]
                q = x[i, j]["keys"]
                result = {}
                for mode, options in OPTIONS.items():
                    clock = monotonic()
                    v = volume.predict(q, prior["scores"], **options)
                    times[mode] += monotonic() - clock
                    result[mode] = v.record()
                    gains[mode].append((v.bits_saved, v.margin))
                rows.append(
                    dict(
                        pair=i,
                        slot=j,
                        library=name,
                        index=ledger[i, j]["index"],
                        previous=prior["winner"],
                        votes=result,
                        question=x[i, j]["packet"],
                    )
                )
        stats = {}
        for k in MODES:
            bits, margins = np.array(gains[k]).T
            stats[k] = dict(
                mean_bits_saved_on_winner=float(bits.mean()),
                median=float(np.median(bits)),
                min_gap=float(margins.min()),
                near=int((margins <= 1e-8).sum()),
                ties=int((margins == 0).sum()),
            )
        measures[name] = dict(
            positions=int(volume.lengths.sum()),
            classes=volume.classes,
            times=dict(times),
            summary=stats,
        )
        print(name, dict(times), flush=True)
        del volume
    assert len(rows) == 640
    bound = (
        fit["bindings"]
        | data["bindings"]
        | s.bind(
            s.R / "rank.py",
            s.path("fit"),
            notes.path("channels"),
            notes.R / "rank.py",
            s.centered.R / "write.py",
        )
    )
    s.publish(
        "rank",
        t,
        bound,
        channels=s.CHANNELS,
        fit=pin,
        load_s=load_s,
        baseline=s.PANEL,
        ledger=c.rows(s.RANK, rows),
        measurements=measures,
        cases=len(rows),
        modes=list(MODES),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
