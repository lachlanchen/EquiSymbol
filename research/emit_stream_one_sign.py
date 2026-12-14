"""Score the sealed pictures with the calibrated single-sign gate before checking correctness."""

from __future__ import annotations

from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from radial.stream_one_sign import Sensor, original
from research import train_stream_one_sign as fit
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

source = fit.source
OUT = fit.PUBLIC / "freeze.json"
DATA = fit.HERE / "scores.jsonl.gz"
FILES = (
    "research/emit_stream_one_sign.py",
    "radial/stream_one_sign.py",
    "research/stream_exam_kit.py",
    "research/emit_stream_inline.py",
)


def bindings():
    return {p: sha(p) for p in FILES}


def engine(pin):
    reg = fit.verify(pin)
    source.signs(reg["material"])
    return Sensor.open(fit.FROZEN, reg["weights"], reg["calibration"]["threshold"])


def inputs():
    panel = read(source.BANK / "panel.json")
    with ZipFile(source.BANK / "proof.zip") as z:
        names = z.namelist()
        assert names == [f"{i:04}.png" for i in range(3712)]
        for i, k in enumerate(names):
            raw = z.read(k)
            assert panel[i]["key"] == k and panel[i]["png"] == source.h(raw)
            yield i, raw
    assert len(panel) == 4202
    for i, raw in enumerate(source.paragraphs(), 3712):
        assert panel[i]["key"] is None and panel[i]["png"] == source.h(raw)
        yield i, raw


def decide(raw, sensor):
    t = perf_counter()
    img = original(raw)
    p = sensor.probability(img)
    time = perf_counter() - t
    return dict(
        png=source.h(raw),
        width=img.width,
        height=img.height,
        p=p,
        direct=p > sensor.threshold,
        seconds=time,
    )


def restore(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("No authenticated predictions")
    f = read(OUT)
    classifier = engine(f["fit"])
    assert f["code"] == bindings() and classifier.threshold == f["threshold"]
    rows = list(load_rows(DATA, f["rows"]))
    assert len(rows) == f["total"] == 4202
    for i, row in enumerate(rows):
        assert (
            row["ordinal"] == i
            and 0 <= row["p"] <= 1
            and row["direct"] == (row["p"] > classifier.threshold)
        )
    return f, classifier, rows


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and not OUT.exists() and not DATA.exists()
    code = bindings()
    classifier = engine(pin)
    rows = [dict(ordinal=i, **decide(raw, classifier)) for i, raw in inputs()]
    assert len(rows) == 4202 and code == bindings()
    stamp = save_rows(DATA, rows)
    times = np.array([r["seconds"] for r in rows])
    stats = receipt(cg, t)
    assert stats["seconds"] < 5400 and not stats["swap_bytes"]
    write(
        OUT,
        dict(
            code=code,
            threshold=classifier.threshold,
            weights=classifier.weight_sha,
            fit=pin,
            rows=stamp,
            total=len(rows),
            decisions_per_second=len(rows) / times.sum(),
            decision_time_quantiles={
                k: np.quantile(t, [0.5, 0.95, 0.99]).tolist()
                for k, t in dict(all=times, drawings=times[:3712], pages=times[3712:]).items()
            },
            cost=stats,
        ),
    )
    print(sha(OUT), stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
