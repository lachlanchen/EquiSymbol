"""Read original predictions, masks and pictures without any answer key."""

from __future__ import annotations
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from equisymbol.visual_dialogue import search_ink as visual
from research.glyph_reentry import emit as original, seal, study as prior
from research.printed_address import source as pages, seal as printed
from research.visual_dialogue import common as c

A = c.BASE / "visual-competition"
R = Path("research/visual_competition")
W = Path.home() / ".cache/equisymbol/visual-competition"
STAGES = ("score", "seal", "result", "recount")
RECORDS = "competition.jsonl.gz"
PIXELS = "glyphs.zip"
CREDIT = "credits.jsonl.gz"
EMIT = "6a9fb032512f0deba0e2cf71bf89cbbdec45065b624c284c4160607ba0307d6a"
SEALED = "553741f8bca487b4bd70ad688d1bb1c7333b0d75d0695e8c16c54d76a2392156"
NAMED = "bb4a98d5a4b00c508693e129a3ef9e246bf9164aeef5d2ece46f80ad966726fc"
RECOUNT = "67c7fe1910ff1da56aa8d877ace21faebcc0f35ba15f008238aa5854c26a480f"
PROOF = "fe765be67b4045aaa5a075d4c3321d68da5afe63aedff85881362496f7d0099f"
METHOD = "9ae3c3f53ef60740e08fb6f4b2f6c431554db706270e0f079d26a8c67ea4e4a1"
PLAN = "a3de07c967c00d2969d07f0ac8d517cafd93e262b859514e3005cfabaf19467b"
MODULE = "research/formal/VisualCompetition.lean"
PINS = {
    str(A / "proof.json"): PROOF,
    str(A / "protocol.md"): PLAN,
    str(A / "method.md"): METHOD,
    str(prior.path("emit")): EMIT,
    str(prior.path("seal")): SEALED,
    str(prior.path("recount")): RECOUNT,
    str(prior.path("named")): NAMED,
}

CUES = ("optical", "auxiliary", "edit", "spelling")
CHOICES = (
    "map",
    "combined",
    *CUES,
    *("direct_" + x for x in CUES),
    "optical_exchanged",
    "log_auxiliary",
    "log_spelling",
    "recheck",
    "recheck_exchanged",
    "grouped",
    "early",
)


def path(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    return A / (stage + ".json")


def begin(stage):
    t = c.start()
    if stage != "score" and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(t)["memory.max"]) > 10 << 30
    ):
        raise RuntimeError("Use the processor alone")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PINS)
    m = c.read(A / "proof.json", PROOF)["modules"][MODULE]
    c.check(MODULE, m["source"])
    assert m["count"] == 38
    os.umask(0o077)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise RuntimeError("Private storage only")
    return t


def bind(*files):
    return PINS | c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            MODULE,
            R / "reference.py",
            c.M / "visual_competition.py",
            prior.R / "seal.py",
            prior.R / "emit.py",
            *files,
        ]
    )


def read(stage, h):
    if not h:
        raise ValueError("External SHA")
    obj = c.read(path(stage), h)
    assert obj["stage"] == stage and PINS.items() <= obj["bindings"].items()
    c.verify(obj["bindings"])
    return obj, obj["bindings"] | {str(path(stage)): h}


def release(stage, t, b, **values):
    c.verify(b)
    cost = c.cost(t)
    assert cost["wall_s"] < (7200 if stage == "score" else 3600) and not int(
        cost["memory.swap.peak"]
    )
    pin = c.save(path(stage), dict(stage=stage, cost=cost, bindings=b, **values))
    path(stage).chmod(0o644)
    print(stage, round(cost["wall_s"], 2), pin, flush=True)


def source():
    lock, h = prior.read("seal", SEALED)
    assert lock["verified"] and lock["emit"] == EMIT
    entry, b, roster, parts = seal.closure(EMIT)
    assert len(roster) == 1584 and set(roster[0]) == set(pages.PUBLIC_KEYS)
    assert entry["counts"]["proposals"] == 1584 * 96
    for k, v in entry["weights"].items():
        c.check(prior.weight(k), v)
    return (entry, roster, parts), b | h


def answers(parts):
    for part in parts:
        yield from printed.content(part)


def sequence(bundle):
    entry, roster, parts = bundle
    with (prior.W / original.CODE).open("rb") as fd, ZipFile(pages.IMAGES) as z:
        for src, ask, row in zip(
            roster, answers(parts), seal.records(entry), strict=True
        ):
            assert all(
                ask[k] == row[k] == src[k] for k in ("id", "ordinal", "rgb", "size")
            )
            q = {}
            text = {}
            for key in prior.VIEWS:
                raw = row["queries"][key]
                msg = ask["views"][key]
                assert msg["packet"] == raw["packet"]
                text[key] = msg["record"]["text"] or ""
                q[key] = (
                    None if raw["code"] is None else seal.from_bytes(fd, raw["code"])[0]
                )
            obs = seal.from_bytes(fd, row["index"], len(row["boxes"]))
            assert len(obs) == len(row["boxes"]) == 96
            cue = {k: visual.affinity(obs, q[k]) for k in q}
            fg = ask["views"]["intact"]["logits"]["distribution"]
            assert c.digest(bytes.fromhex(fg)) == row["views"]["intact"]["map_sha"]
            field = original.field(fg, src["grid"])
            loc = visual.log_map(np.asarray(row["boxes"]), tuple(row["size"]), *field)
            scores = visual.scores(
                np.asarray(row["confidence"], float),
                cue["intact"],
                loc,
                cue["exchanged"],
            )
            for k, v in scores.items():
                old = row["views"]["intact"]["arms"][k]
                assert (
                    int(v.argmax()) == old["choice"]
                    and abs(v.max() - old["score"]) < 1.0e-8
                )
            yield row, pages.member(z, src), text, obs, cue, scores
        assert not fd.read(1)


def records(entry):
    return c.consume(W / RECORDS, entry["files"][RECORDS])
