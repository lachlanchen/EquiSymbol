"""Separate held language, training expense and the footprint at inference."""

from __future__ import annotations
import sys
from time import perf_counter
from pathlib import Path

from safetensors import safe_open
import math
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA
from radial.ilm.tokens import NATIVE, TILES, lexicon
from research.glyph_law import inputs as src
from research.glyph_law.student import engine, emit, translations as tr, retention as keep
from research.stream_legend import read, sha, write

RESULT = engine.PUBLIC / "decision.json"


def inventory(path, expected=None):
    if not path.is_file():
        raise ValueError(path)
    digest = sha(path)
    if expected is not None and expected != digest:
        raise ValueError("Changed asset", path)
    return dict(sha256=digest, bytes=path.stat().st_size)


def cardinality(path, prefix=""):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return sum(
            math.prod(handle.get_slice(k).get_shape()) for k in handle.keys() if k.startswith(prefix)
        )


def accounting(variants):
    # Common to text input and optional projections of visible replies.
    lexicon()
    palette = Path("models/glyph-stream/tiles")
    paint = src.atlas.ATLAS
    bank = read(src.atlas.RECEIPT)
    assert sha(src.atlas.RECEIPT) == src.BANK
    pure = {CAMERA: CAMERA_SHA, paint: bank["atlas"]}
    optional = {
        src.PAPER: src.redraw.PAPER,
        src.atlas.TABLE: bank["teacher"],
        Path("models/glyph-stream/bytes.json"): NATIVE,
        **{p: None for p in sorted(palette.iterdir()) if p.is_file()},
    }
    shared = {str(p): inventory(p, d) for p, d in {**pure, **optional}.items()}
    bare = sum(shared[str(p)]["bytes"] for p in pure)
    access = sum(shared[str(p)]["bytes"] for p in optional)
    projection = cardinality(src.PAPER, "names.")
    assert projection == 460117
    reports = {}
    for arm, r in variants.items():
        folder = src.LOCAL if arm == "shared" else engine.LOCAL
        weight = folder / arm / "writer.safetensors"
        compact = inventory(weight, r["model"])
        n = cardinality(weight)
        assert n == r["parameters"]["writer"] and r["parameters"]["camera"] == 908352
        assert r["parameters"]["in_loop_projection"] == 0 and r["parameters"]["surfaces"] == 37729
        assert n == (54683238 if arm == "shared" else 4107678)
        vision = n + r["parameters"]["camera"]
        reports[arm] = dict(
            learned_ink=vision,
            learned_with_spelling=vision + projection,
            writer=n,
            weight=compact,
            visual_files=bare + compact["bytes"],
            with_text_files=bare + access + compact["bytes"],
        )
    factors = {
        a: {
            k: reports["shared"][k] / reports[a][k]
            for k in (
                "learned_ink",
                "learned_with_spelling",
                "visual_files",
                "with_text_files",
                "writer",
            )
        }
        for a in emit.VISUAL
    }
    return dict(
        files=shared,
        ink_bytes=bare,
        additional_text_bytes=access,
        atlas=TILES,
        interpreter=projection,
        totals=reports,
        ratio=factors,
    )


def measured(reports):
    out = {}
    for arm in ("shared", *emit.VISUAL):
        item = reports[arm]
        out[arm] = dict(
            release=item["release"],
            weights=item["model"],
            startup=item["init"],
            cost=item["cost"],
            joules=item["board_joules"],
            requests=sum(a["n"] for a in item["outputs"].values()),
            response_seconds=sum(a["seconds"] for a in item["outputs"].values()),
        )
    assert len({v["requests"] for v in out.values()}) == 1
    return out


def quality(main, extra, retention, ratios):
    """A pass qualifies for independent product checks, never automatic replacement."""
    verdict = {}
    for arm in emit.VISUAL:
        tests = dict(
            tenfold=ratios[arm]["learned_with_spelling"] >= 10,
            original=main["preservation"][arm]["passed"],
            confirmation=extra["preservation"][arm]["passed"],
            retention=retention[arm]["passed"],
        )
        verdict[arm] = dict(
            checks=tests,
            qualified=all(tests.values()),
            text_assistant_first_sample=main["text"][arm]["passed"],
        )
    return dict(
        arms=verdict,
        guidance_advantage=main["transfer"]["passed"] and extra["transfer"]["passed"],
        replacement_requires_visual_replay=True,
    )


def collect(primary, additional, retention):
    start = perf_counter()
    cap = src.bounds(8, False)
    if RESULT.exists():
        raise FileExistsError(RESULT)
    measures = {}
    books = {}
    signatures = {}
    for task, pin in ((tr.TASK, primary), (tr.SUPPLEMENT, additional), (keep.TASK, retention)):
        doc = engine.PUBLIC / task / "result.json"
        assert sha(doc) == pin
        grade = read(doc)
        if task != keep.TASK:
            assert grade["code"] == sha(tr.__file__) and grade["n"] == (2048 if task == tr.TASK else 448)
            assert sha(tr.location(task)[1]) == grade["file"]
            assert tr.decision(grade) == grade["decision"]
            seal = grade["source"]
        else:
            assert grade["code"] == sha(keep.__file__)
            seal = grade["freeze"]
            required = list(read(keep.earlier.RESULT)["decisions"]["shared"]["conditions"])
            assert len(required) == 14
            assert keep.preservation(grade["statistics"], required) == grade["decisions"]
        _, reports = emit.check(task, seal)
        records = {a: reports[a] for a in ("shared", *emit.VISUAL)}
        if not signatures:
            signatures = {a: t["release"] for a, t in records.items()}
            footprint = accounting(records)
        else:
            assert signatures == {a: t["release"] for a, t in records.items()}
        books[task] = grade
        measures[task] = measured(records)
    assert books[tr.SUPPLEMENT]["reference"] == books[tr.TASK]["source"]
    assert signatures["shared"] == engine.small.TEACHER
    status = quality(
        books[tr.TASK]["decision"],
        books[tr.SUPPLEMENT]["decision"],
        books[keep.TASK]["decisions"],
        footprint["ratio"],
    )
    fits = {}
    for arm, digest in signatures.items():
        file = (src.PUBLIC if arm == "shared" else engine.PUBLIC) / arm / "fit.json"
        assert sha(file) == digest
        entry = read(file)
        fits[arm] = dict(
            sha256=digest,
            source=entry["weights"],
            updates=entry["updates"],
            active=entry["active"],
            draws=entry["draws"],
            sessions=entry["sessions"],
            inference_teacher=False,
            online_teacher=arm == "guided",
        )
    assert fits["solo"]["draws"] == fits["guided"]["draws"]
    cost = src.receipt(cap, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        RESULT,
        dict(
            code=sha(__file__),
            protocol=engine.PROTOCOL,
            translations=primary,
            additional=additional,
            retention=retention,
            footprint=footprint,
            decision=status,
            training=fits,
            inference=measures,
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), status, flush=True)


if __name__ == "__main__":
    collect(*sys.argv[1:])
