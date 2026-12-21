"""Authenticate the closed study and independently recount delivery by question."""

from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
from time import perf_counter
import sys

import numpy as np
import torch
from equisymbol.answer_ink import Reader, samples
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.visual_dialogue import common as c
from . import independent as ind

OUT = c.BASE / "visible-answer"
FOLDER = Path("models/glyph-stream/visible-answer")
SEED = 1200407
MAIN = ("strict", "identity", "relaxed", "occurs", "visual", "position")
COLUMNS = MAIN + ("rule", "serif")
MODES = ("photo", "choice")
GROUPS = ("en", "zh", "science")
AUX = ("visual", "position")


def paired(a, b, draw):
    d = a.astype(int) - b.astype(int)
    gains = int((d == 1).sum())
    losses = int((d == -1).sum())
    q = np.percentile((d[draw]).sum(1) / len(d), [2.5, 97.5])
    return dict(
        delta=(gains - losses) / len(d), wins=gains, losses=losses, ci=q.tolist()
    )


def matrix(decisions, control):
    assert len(decisions) == 112
    subset = [(rid, ind) for rid, x in decisions.items() for ind in x]
    assert len(subset) == 224 and all(
        list(row) == ["plain", "second"] for row in decisions.values()
    )
    three = np.array(
        [[[m[k] for k in COLUMNS] for m in row.values()] for row in decisions.values()],
        bool,
    )
    assert three.shape == (112, 2, len(COLUMNS))
    both = three.all(1)
    out = {}
    for name, x in zip(
        ("both", "plain", "second"), (both, three[:, 0], three[:, 1]), strict=True
    ):
        counts = dict(zip(COLUMNS, map(int, x.sum(0)), strict=True))
        assert {k: counts[k] for k in MAIN} == control[name]
        out[name] = counts
    col = dict(zip(COLUMNS, both.T, strict=True))
    assert (
        np.all(col["occurs"] >= col["visual"])
        and np.all(col["occurs"] >= col["rule"])
        and np.all(col["occurs"] >= col["serif"])
    )
    sample = np.random.Generator(np.random.PCG64(SEED)).integers(112, size=(10000, 112))
    delta = {
        k: paired(col["visual"], v, sample) for k, v in col.items() if k != "visual"
    }
    for k, saved in control["paired"].items():
        new = delta[k]
        assert saved["wins"] == new["wins"] and saved["losses"] == new["losses"]
        np.testing.assert_allclose(
            [new["delta"]] + new["ci"],
            [saved["delta"]] + saved["ci"],
            rtol=0,
            atol=5e-15,
        )
    out["paired"] = delta
    out["both_available_but_missed"] = int(sum(col["occurs"] & ~col["visual"]))
    out["not_deliverable"] = int(sum(~col["occurs"]))
    return out


def validate(protocol, answers, score):
    c.check(OUT / "controls.md", protocol)
    c.check(ind.FONT, ind.FONT_SHA256)
    results = c.read(OUT / "result.json", score)
    raw = c.read(OUT / "answers.json", answers)
    assert results["source"] == answers and raw["calls"] == 1344
    assert (
        results["training"] == raw["training"]
        and results["seed"] == SEED
        and results["draws"] == 10000
    )
    c.verify(raw["bindings"])
    train = c.read(OUT / "training.json", raw["training"])
    c.verify(train["bindings"])
    fit = c.read(FOLDER / "fit.json", train["fit"])
    assert fit["files"] == train["files"]
    for f, h in fit["files"].items():
        c.check(FOLDER / f, h)
    data = c.HOME / "visible-answer" / "replies"
    for f, h in raw["files"].items():
        c.check(data / f, h)
    return raw, results, data, train["fit"]


def extract(z, sha):
    b = z.read(sha + ".eqg")
    assert c.digest(b) == sha
    return Carrier.receive(lexicon(), b)


def compare(seq, meta, part, dense, reader, stat):
    original = seq.ink
    a, b = meta["start"], meta["stop"]
    assert part.ink.fingerprint == meta["fingerprint"]
    assert original.cells[a:b] == part.ink.cells
    stat["packets"] += 1
    if not len(original):
        assert a is b is meta["mass"] is None
        return None
    assert 0 <= a < b <= len(original)
    logits = dense(original)
    exact, p = ind.exhaustive(logits)
    stat["intervals"] += len(original) * (len(original) + 1) // 2
    stat["float64_winner_difference"] += int(exact != (a, b))
    stat["float64_mass_error"] = max(stat["float64_mass_error"], abs(p - meta["mass"]))
    native = reader(
        samples(original)[None], torch.ones(1, len(original), dtype=torch.bool)
    )[0].numpy()
    stat["scores"] += native.size
    stat["score_error"] = max(
        stat["score_error"], float(np.max(np.abs(logits - native)))
    )
    where, val = ind.exhaustive(native)
    assert where == (a, b) and abs(val - meta["mass"]) < 1e-10
    stat["enumerated_mass_error"] = max(
        stat["enumerated_mass_error"], abs(val - meta["mass"])
    )
    return where


@torch.inference_mode()
def run(protocol, answers, score):
    mark = c.timeline()
    torch.set_num_threads(1)
    if (OUT / "recount.json").exists():
        raise FileExistsError("Keep the original verification")
    raw, res, data, pin = validate(protocol, answers, score)
    files = c.pins(
        ["research/visible_answer/" + p + ".py" for p in ("recount", "independent")]
        + [
            OUT / "answers.json",
            OUT / "result.json",
            OUT / "controls.md",
            FOLDER / "fit.json",
        ]
    )
    native = {
        k: Reader.load(FOLDER, position_only=k == "position", expected=pin) for k in AUX
    }
    dense = {
        k: ind.Weights(FOLDER / (k + ".safetensors"), k == "position") for k in AUX
    }
    received = list(
        c.consume(data / "answers.jsonl.gz", raw["files"]["answers.jsonl.gz"])
    )
    assert len(received) == 672
    measurements = Counter()
    status = {k: Counter() for k in AUX}
    face = ind.Typeface()
    visual = native["visual"]
    output = []
    stats = defaultdict(Counter)
    with ZipFile(data / "glyphs.zip") as z:
        for row in received:
            assert set(row["turns"]) == set(MODES) and row["group"] in GROUPS
            for mode, item in row["turns"].items():
                entry = item["record"]
                seq = extract(z, item["packet"])
                assert (
                    seq.ink.fingerprint == entry["visible"]
                    and item["files"]["answer.eqg"] == item["packet"]
                )
                locs = {}
                for k in AUX:
                    picked = item["selected_ink"][k]
                    locs[k] = compare(
                        seq,
                        picked,
                        extract(z, picked["packet"]),
                        dense[k],
                        native[k],
                        status[k],
                    )
                measurements["calls"] += 1
                if (
                    entry["valid"]
                    and entry["stop"] in ("close", "stop")
                    and entry["text"] is not None
                ):
                    text = entry["text"]
                    assert (
                        not seq.unidentified
                        and text == "".join(seq.characters)
                        and len(text) == len(seq.ink)
                    )
                    tick = perf_counter()
                    locs["rule"] = ind.rule(text)
                    measurements["rule_wall_s"] += perf_counter() - tick
                    locs["serif"] = None
                    if text:
                        other = face.paint(text)
                        a = visual.select(other)
                        locs["serif"] = (a.start, a.stop)
                        stats[mode, row["group"]]["reprinted"] += 1
                        stats[mode, row["group"]]["cells"] += len(text)
                        stats[mode, row["group"]]["same_cells"] += sum(
                            u == v
                            for u, v in zip(seq.ink.cells, other.cells, strict=True)
                        )
                        stats[mode, row["group"]]["location_changed"] += int(
                            locs["serif"] != locs["visual"]
                        )
                    measurements["complete"] += 1
                else:
                    text = None
                output.append((row["id"], row["view"], row["group"], mode, text, locs))
    assert measurements["calls"] == 1344
    # Only after processing all inputs, including the controls, read the key.
    panel = c.read(c.BASE / "print-reading/selection.json", raw["panels"])
    test = c.HOME / "print-reading/test.keys.jsonl.gz"
    key = {r["id"]: r["answer"] for r in c.consume(test, panel["keys"]["test"])}
    assert len(key) == 768
    rows = defaultdict(dict)
    for q, view, g, m, text, locs in output:
        seq = rows[m, g].setdefault(q, {})
        assert view not in seq
        seq[view] = (
            dict.fromkeys(COLUMNS, False)
            if text is None
            else ind.grades(text, g == "science", key[q], locs)
        )
    check = {}
    for m in MODES:
        check[m] = {}
        for g in GROUPS:
            r = matrix(rows[m, g], res["scores"][m][g])
            r["appearance"] = dict(stats[m, g])
            check[m][g] = r
    main = check["choice"]
    passes = all(
        main[g]["paired"][k]["ci"][0] > 0
        for g in GROUPS
        for k in ("strict", "position")
    )
    harder = all(main[g]["paired"]["relaxed"]["ci"][0] > -0.05 for g in GROUPS)
    assert passes == res["delivery"] and harder == res["within_five_points"]
    c.verify(files)
    print(
        c.save(
            OUT / "recount.json",
            dict(
                bindings=files,
                score=score,
                font=ind.FONT_SHA256,
                face=2,
                missing=sum(face.missing.values()),
                blank_nonspace=sum(face.empty.values()),
                evaluation=check,
                delivery=passes,
                within_five_points=harder,
                audit=status,
                measurements=measurements,
                cost=c.cost(mark),
            ),
        )
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
