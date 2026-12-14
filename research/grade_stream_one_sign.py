"""Measure retained pixels and false whole-image admissions at the fixed cutoff."""

from __future__ import annotations
from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np

from radial.stream_folio import Glyph
from radial.stream_one_sign import AutoInput, original
from radial.glyph_input import GlyphInput
from research import emit_stream_one_sign as trial
from research import replay_stream_image_input as page_test
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

source = trial.source
OUT = source.EVIDENCE / "result.json"
DATA = source.HERE / "checks.jsonl.gz"
FILES = (
    "radial/glyph_input.py",
    "radial/stream_image_input.py",
    "radial/stream_exchange.py",
    "radial/stream_ink_sheet.py",
    "research/grade_stream_one_sign.py",
)
SEED = 8123212
ARMS = ("calibrated", "half", "square", "always", "camera")
DRAWS = 10_000


def decisions(row):
    w, h = row["width"], row["height"]
    return dict(
        calibrated=row["direct"],
        half=row["p"] > 0.5,
        square=3 * h <= 4 * w and 3 * w <= 4 * h,
        always=True,
        camera=False,
    )


def averages(values):
    by = {k: np.array(v, dtype=np.float64) for k, v in values.items()}
    x = (by["first"] + by["second"]) / 2
    assert x.ndim == 1 and len(x) == len(by["square"]) and all(t.shape == x.shape for t in by.values())
    natural = np.mean([by[k] for k in ("horizontal", "vertical") if k in by], axis=0)
    return dict(
        sensitivity=x,
        false_pair=natural,
        balanced_square=(1 + x - by["square"]) / 2,
        balanced_pair=(1 + x - natural) / 2,
    )


def rates(data, rng):
    arm = {}
    arrays = {}
    expected = list(range(len(data["first"])))
    assert all(sorted(m) == expected for m in data.values())
    sample = rng.integers(len(expected), size=(DRAWS, len(expected)))
    for k in ARMS:
        by = {name: [rows[i][k] for i in expected] for name, rows in data.items()}
        indicators = averages(by)
        arrays[k] = indicators
        arm[k] = dict(
            mean={metric: float(v.mean()) for metric, v in indicators.items()},
            count={name: int(sum(v)) for name, v in by.items()},
        )
    diff = {}
    for k in ARMS[1:]:
        d = arrays["calibrated"]["balanced_square"] - arrays[k]["balanced_square"]
        diff[k] = dict(
            mean=float(d.mean()), lower_upper=np.quantile(d[sample].mean(1), [0.025, 0.975]).tolist()
        )
    return dict(blocks=len(expected), arms=arm, calibrated_minus=diff)


def grade(rows):
    slices = defaultdict(lambda: defaultdict(dict))
    pages = Counter({k: 0 for k in ARMS})
    first = {}
    for row in rows:
        k, i, v = row["group"], row["index"], row["view"]
        d = row["decisions"]
        if k == "paragraph":
            pages.update(d)
        else:
            assert i not in slices[k][v]
            slices[k][v][i] = d
        if d["calibrated"] != row["single"]:
            first.setdefault(k + ":" + v, row["ordinal"])
    rng = np.random.Generator(np.random.PCG64(SEED))
    summary = {k: rates(slices[k], rng) for k in ("portfolio", *source.HISTORY)}
    port = summary["portfolio"]
    assert port["blocks"] == 256 and all(summary[k]["blocks"] == 128 for k in source.HISTORY)
    gates = dict(
        portfolio_single=port["arms"]["calibrated"]["mean"]["sensitivity"] > 0.85,
        portfolio_pair=port["arms"]["calibrated"]["mean"]["false_pair"] < 0.05,
        portfolio_balanced=port["calibrated_minus"]["square"]["lower_upper"][0] > 0,
        paragraphs=pages["calibrated"] == 0,
    )
    for k in source.HISTORY:
        q = summary[k]["arms"]["calibrated"]["mean"]
        gates[k + "_single"] = q["sensitivity"] >= 0.85
        gates[k + "_pair"] = q["false_pair"] < 0.05
    return dict(groups=summary, page_singles=dict(pages), first_error=first, checks=gates)


def preserved(reader, raw, rgba):
    start = perf_counter()
    u = reader.inspect(raw)
    elapsed = perf_counter() - start
    info = u.index[0]
    assert info["mode"] == "whole" and info["source"] == source.h(raw)
    assert len(u.visual) == 1
    tile = u.visual.cells[0]
    assert info["boxes"] == ((0, 0, tile.width, tile.height),)
    assert tile == tile.anonymous() and tile == Glyph.from_image(original(raw))
    b = reader.export(u, packet=True)
    # Check each available carrier after the native reader has recovered its pixels.
    from radial.stream_folio import Folio

    for page in (
        Folio.read(b["input-000.png"]),
        reader.unpack(b["input.html"]),
        reader.unpack(b["input.eqg"]),
    ):
        cell = page.cells[0]
        assert len(page) == 1 and cell.digest == rgba == tile.digest and cell.rgba == tile.rgba
    pixels = tile.pixels()
    transparent = pixels[:, :, 3] == 0
    return dict(
        artifacts={k: source.h(v) for k, v in b.items()},
        rgba=rgba,
        rgb_under_transparent=int(np.count_nonzero(np.any(pixels[transparent, :3], axis=-1))),
        transparent=int(transparent.sum()),
        elapsed=elapsed,
        score=info["whole_probability"],
    )


def page_response(layer, raw, expected):
    start = perf_counter()
    try:
        entry = layer.inspect(raw)
    except (ValueError, RuntimeError, OSError) as err:
        return dict(seconds=perf_counter() - start, error=type(err).__name__, same=False)
    return dict(
        seconds=perf_counter() - start,
        count=len(entry.visual),
        visual=entry.visual.fingerprint,
        same=len(entry.visual) == 1 and entry.visual.cells[0].digest == expected,
        mode=entry.index[0]["mode"],
    )


def count_camera(data):
    c = Counter()
    for obs in data:
        c["cases"] += 1
        c["exact"] += int(obs["same"])
        c["exceptions"] += int("error" in obs)
        if "count" in obs:
            c["one"] += int(obs["count"] == 1)
    return dict(c)


def trace(gate, camera, classifier):
    reader = AutoInput(classifier, release=camera)
    old = GlyphInput(release=camera)
    assert reader.route == old.route
    manifest = read(source.BANK / "panel.json")
    clock = read(page_test.RESULT)
    reference = list(load_rows(page_test.DATA, clock["ledger"]))
    assert len(reference) == 490 and reader.route == clock["choice"]
    records = []
    controls = defaultdict(list)
    kept = []
    page = []
    for (i, raw), info, predicted in zip(trial.inputs(), manifest, gate, strict=True):
        key = source.h(raw)
        assert key == info["png"] == predicted["png"] and i == predicted["ordinal"]
        kind = info["group"]
        idx = info["index"]
        view = info["view"]
        assert info["single"] == (view in {"first", "second", "changed0", "changed1"})
        choices = decisions(predicted)
        record = dict(
            ordinal=i, group=kind, index=idx, view=view, single=info["single"], decisions=choices
        )
        if kind == "paragraph":
            assert key == reference[idx]["source"]
            if idx < 10:
                expected = page_response(old, raw, None)
                actual = page_response(reader, raw, None)
                assert "error" not in expected
                record["camera"] = expected
                record["routed"] = actual
                record["restored"] = expected["visual"] == actual.get("visual")
                page.append(record["restored"])
        else:
            assert (info["width"], info["height"]) == (predicted["width"], predicted["height"])
            if view in {"first", "second"} and idx < 8:
                old_result = page_response(old, raw, info["rgba"])
                controls[kind].append(old_result)
                record["camera"] = old_result
            if choices["calibrated"]:
                rec = preserved(reader, raw, info["rgba"])
                assert rec["score"] == predicted["p"]
                record["returned"] = rec
                kept.append(rec)
        records.append(record)
    assert (
        len(records) == 4202
        and len(page) == 10
        and len(controls) == 4
        and all(len(c) == 16 for c in controls.values())
    )
    pixel = dict(
        n=len(kept),
        pages_equal=sum(page),
        camera={k: count_camera(v) for k, v in controls.items()},
        singles=sum(r["single"] and "returned" in r for r in records),
        direct_median_seconds=float(np.median([r["elapsed"] for r in kept])) if kept else None,
        transparent_pixels=sum(r["transparent"] for r in kept),
        hidden_nonzero=sum(r["rgb_under_transparent"] for r in kept),
    )
    return (
        records,
        pixel,
        dict(choice=reader.route, original_bytes=clock["cold"][reader.route]["model_bytes"]),
    )


def main(pin, camera):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or not camera or sha(page_test.RESULT) != camera:
        raise ValueError("Missing release")
    assert not OUT.exists() and not DATA.exists()
    code = {p: sha(p) for p in FILES}
    f, classifier, rows = trial.restore(pin)
    checks, pixels, storage = trace(rows, camera, classifier)
    summary = grade(checks)
    summary["checks"]["pages_exact"] = pixels["pages_equal"] == 10
    summary["checks"]["pixels"] = pixels["n"] == sum(r["direct"] for r in rows[:3712])
    storage["increment_bytes"] = fit_bytes = trial.fit.FROZEN.stat().st_size
    storage["with_gate"] = storage["original_bytes"] + fit_bytes
    stats = receipt(cg, start)
    assert stats["seconds"] < 5400 and not stats["swap_bytes"]
    assert (
        code == {p: sha(p) for p in FILES} and sha(page_test.RESULT) == camera and sha(trial.OUT) == pin
    )
    stamp = save_rows(DATA, checks)
    write(
        OUT,
        dict(
            **summary,
            pixels=pixels,
            eligible=all(summary["checks"].values()),
            ledger=stamp,
            cost=stats,
            seed=SEED,
            draws=DRAWS,
            predictions=pin,
            fit=f["fit"],
            weights=f["weights"],
            threshold=f["threshold"],
            camera=camera,
            model=storage,
            code=code,
        ),
    )
    print(sha(OUT), summary["checks"], stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
