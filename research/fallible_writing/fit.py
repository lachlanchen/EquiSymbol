"""Fit two scalar location decisions. Neither optical transcriptions nor held targets enter."""

from __future__ import annotations
import sys
from time import perf_counter
import numpy as np

from equisymbol.visual_dialogue import search_ink as visual
from equisymbol.visual_dialogue.fallible_writing import LEVELS, Channels
from research.visual_competition import study as earlier
from research.glyph_reentry import result as original
from research.bilingual_evidence import source as new
from . import envelope, study as s
from .study import c

LEDGER = "fit.jsonl.gz"
STYLES = ("return", "constant")


def hit(box, truth):
    def area(q):
        return (q[2] - q[0]) * (q[3] - q[1])

    if area(box) <= 0 or area(truth) <= 0:
        raise ValueError("Empty region")
    intersection = 1
    for j in (0, 1):
        intersection *= max(0, min(box[j + 2], truth[j + 2]) - max(box[j], truth[j]))
    return int(3 * intersection >= area(box) + area(truth))


def collect(pin, source):
    old = earlier.prior
    checked, h = old.read("recount", pin)
    if not checked["verified"]:
        raise ValueError("Unrecounted source")
    receipts, b = old.read("result", checked["result"])
    assert receipts["seal"] == earlier.SEALED and receipts["named"] == earlier.NAMED
    _, hs, _, labels, answers, _, _ = original.access(earlier.SEALED, earlier.NAMED)
    (packet, roster, _), hb = earlier.source()
    bound = (
        h
        | b
        | hs
        | hb
        | s.bind(
            s.R / "fit.py",
            s.R / "envelope.py",
            earlier.R / "study.py",
            old.R / "result.py",
            old.R / "emit.py",
            old.R / "seal.py",
            c.M / "search_ink.py",
            new.s.R / "source.py",
        )
    )
    test, _, ht = new.rows(source)
    target_ids = {x["rgb"] for x in test}
    rows = []
    with (old.W / earlier.original.CODE).open("rb") as stream:
        for plain, obs, truth, reply in zip(
            roster, earlier.seal.records(packet), labels, answers, strict=True
        ):
            assert all(
                plain[k] == obs[k] == truth[k] == reply[k]
                for k in ("ordinal", "id", "rgb", "size")
            )
            output = reply["views"]["intact"]
            assert output["packet"] == obs["queries"]["intact"]["packet"]
            cues = {}
            for key in old.VIEWS:
                raw = obs["queries"][key]["code"]
                cues[key] = earlier.seal.from_bytes(stream, raw)[0] if raw else None
            cue = cues["intact"]
            data = earlier.seal.from_bytes(stream, obs["index"], len(obs["boxes"]))
            f = output["logits"]["distribution"]
            assert c.digest(bytes.fromhex(f)) == obs["views"]["intact"]["map_sha"]
            loc = visual.log_map(
                np.asarray(obs["boxes"]),
                tuple(obs["size"]),
                *earlier.original.field(f, plain["grid"]),
            )
            sim = visual.affinity(data, cue)
            pieces = visual.scores(np.asarray(obs["confidence"], float), sim, loc)
            inputs = Channels.observe(pieces["map"], sim)
            choices = {"combined": inputs.locate(0), "map": inputs.locate(LEVELS)}
            if any(
                obs["views"]["intact"]["arms"][k]["choice"] != v
                for k, v in choices.items()
            ):
                raise ArithmeticError("Mismatch of pure decisions")
            assert len(obs["boxes"]) == 96 and plain["ordinal"] == len(rows)
            rows.append(
                dict(
                    ordinal=len(rows),
                    rgb=plain["rgb"],
                    map=pieces["map"].tolist(),
                    match=sim.tolist(),
                    hits=[hit(box, truth["box"]) for box in obs["boxes"]],
                    crops=obs["boxes"],
                    choices=choices,
                )
            )
        assert not stream.read(1)
    assert len(rows) == 1584
    fitted = {x["rgb"] for x in rows}
    assert len(fitted) == 1349
    return (
        rows,
        bound | ht,
        dict(
            fit=len(fitted),
            transfer=len(target_ids),
            shared=len(target_ids & fitted),
            matching_questions=sum(r["rgb"] in fitted for r in test),
        ),
    )


def calculate(row, style):
    f = Channels.observe(row["map"], row["match"])
    return f.constant() if style == "constant" else f


def calibrate(rows, style):
    t = perf_counter()
    stats = envelope.solve((calculate(x, style), x["hits"]) for x in rows)
    assert stats["endpoints"] == [1316, 1279]
    k = stats["k"]
    # A second pass uses only raw lines and the selected integer.
    earned = 0
    for r in rows:
        fields = calculate(r, style)
        chosen = fields.locate(k)
        earned += r["hits"][chosen]
        r["choices"][style] = chosen
    assert earned == stats["hits"]
    stats["selection_s"] = perf_counter() - t
    stats["rescanned"] = earned
    return stats


def main(plan, proof, recount, source):
    t = s.begin("fit")
    expected = (
        s.A / "protocol.md",
        s.A / "proof.json",
        earlier.prior.path("recount"),
        new.s.path("sources"),
    )
    assert [plan, proof, recount, source] == [s.PINS[str(k)] for k in expected]
    if any(new.s.path(a).exists() for a in ("write", "match", "seal", "result")):
        raise RuntimeError("Fitting precedes transfer observations")
    data, b, overlap = collect(recount, source)
    reports = {k: calibrate(data, k) for k in STYLES}
    pin = c.rows(s.W / LEDGER, data)
    output = s.MODEL / "mix.json"
    asset = c.save(
        output,
        dict(
            format="writing-clue-v1",
            bits=60,
            positions={k: str(rep["k"]) for k, rep in reports.items()},
        ),
    )
    output.chmod(0o644)
    s.publish(
        "fit",
        t,
        b | {str(output): asset},
        ledger=pin,
        overlap=overlap,
        asset=asset,
        models=reports,
    )
    print([(k, v["hits"]) for k, v in reports.items()], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
