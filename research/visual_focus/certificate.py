"""Test the correct-cell bound on each original and anonymous insertion."""

from __future__ import annotations
from collections import Counter
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from equisymbol.visual_dialogue import fovea as f
from . import replies as r, grade, fit, choose as d
from .replies import c, device, v

PLAN = d.E / "certificate.md"
PROOF = d.E / "proof.json"
REPORT = d.E / "coverage.json"
ROWS = d.W / "coverage.jsonl.gz"


def diagnose(p, locations, columns, t, entry, where):
    probabilities = p[0].double().softmax(0).cpu().numpy()
    positions = locations[0].double().cpu().numpy()
    xy = np.asarray(t, dtype=float)
    centre = (xy // f.STRIDE).astype(int)
    index = int(centre[1] * columns + centre[0])
    step = probabilities[index]
    j = probabilities[:-1].argmax()
    err = float(np.max(np.abs(positions[index] - xy)))
    attained = float(np.max(np.abs(np.array([where.x, where.y]) - xy)))
    bound = err + 8 * (1 - step)
    reliable = bool(step > 0.50001)
    if reliable:
        assert j == index and where.accepted and attained <= bound + 0.0001
    enough = reliable and bound <= 4.9999
    if entry["point"] != vars(where):
        raise ValueError("Incorrect spatial state")
    inside = where.accepted and attained <= 5
    if enough:
        assert inside
        diff = np.rint([where.x, where.y]) - np.rint(xy)
        assert np.max(np.abs(diff)) <= 6
        assert (
            np.max(np.abs(diff[:, None] - np.array(r.subject.s.TRIALS)[None, :]).min(1))
            <= 2
        )
    return dict(
        mass=float(step),
        local=float(where.weight),
        action=float(where.visible),
        winner=bool(index == j),
        error=err,
        limit=float(bound),
        achieved=attained,
        reliable=reliable,
        sufficient=bool(enough),
        within=inside,
        accepted=where.accepted,
        strong_rival=bool(j != index and probabilities[j] > 0.50001),
        diffuse=bool(where.accepted and probabilities[j] <= 0.5),
    )


@torch.inference_mode()
def inspect(model, photo, t, entry):
    grid, wh = f.grid([photo])
    gpu = next(model.parameters()).device
    logits, positions = model(grid.to(gpu, dtype=torch.float32) / 255, wh.to(gpu))
    (where,) = f.decode(logits, positions)
    if where.accepted:
        box, crop = f.extract(photo, where.x, where.y)
        assert entry["crop"] == crop.digest and entry["box"] == list(box)
    else:
        assert entry["crop"] is None
    return diagnose(logits, positions, grid.size(-1) // 4, t, entry, where)


def totals(rows):
    got = Counter()
    for item in rows:
        for key in (
            "accepted",
            "winner",
            "reliable",
            "sufficient",
            "within",
            "strong_rival",
            "diffuse",
        ):
            got[key] += int(item[key])
        if item["view"] == "printed":
            a = item["right"]
            got["exact_title"] += a
            got["complete"] += item["complete"]
            got["accurate_location_wrong_title"] += item["within"] and not a
            got["certified_location_wrong_title"] += item["sufficient"] and not a
            got["certified_and_complete"] += item["sufficient"] and item["complete"]
            got["addressed_and_right"] += item["addressed"] and a
    assert got["sufficient"] <= got["within"] <= got["accepted"]
    reliable = [x for x in rows if x["reliable"]]
    return dict(
        rows=len(rows),
        counts=got,
        median_mass=float(np.median([r["mass"] for r in rows])),
        worst_difference=max(
            (x["achieved"] - x["limit"] for x in reliable), default=None
        ),
    )


def run(plan, proof, pin):
    clock = c.start()
    c.check(PLAN, plan)
    c.check(PROOF, proof)
    outcome = c.read(grade.RESULT, pin)
    _, spec, links = grade.load(outcome["freeze"])
    c.check(grade.SCORES, outcome["scores"])
    records = []
    with device.job(0.45) as job:
        assert len(job.gpus) == 1
        first = device.energy(job.gpus)
        model = f.PointNet()
        model.load_state_dict(
            load_file(c.check(fit.WEIGHTS, spec["weights"])), strict=True
        )
        model.eval().requires_grad_(False).to(job.device)
        with v.library() as book:
            for panel, pairs in links.items():
                for i, (row, report) in enumerate(pairs):
                    if row["pool"] != "sign":
                        continue
                    for j, (q, turn) in enumerate(
                        zip(row["questions"], report["turns"], strict=True)
                    ):
                        point, anon, _ = r.localized(book, row, q, j)
                        image = r.ledger.picture(q)
                        status = grade.decision(row, q, turn, "point")
                        meta = dict(
                            panel=panel, rank=row["rank"], question=q["question"]
                        )
                        records.append(
                            dict(
                                **meta,
                                view="printed",
                                **inspect(model, image, point, turn["focus"]),
                                right=status["verbatim"],
                                complete=status["complete"],
                                addressed=status["addressed"],
                            )
                        )
                        if panel == "fresh":
                            alt = turn["altered"]
                            assert r.ink.visual_hash(anon) == alt["source"]
                            records.append(
                                dict(
                                    **meta,
                                    view="inserted",
                                    **inspect(model, anon, point, alt["focus"]),
                                )
                            )
                    if i % 32 == 0:
                        print(panel, i, len(records), flush=True)
        device.tick()
        last = device.energy(job.gpus)
        energy = dict(
            initial=first,
            final=last,
            board_j=device.difference(first, last),
            peak=torch.cuda.max_memory_allocated(),
        )
    groups = {}
    for panel in links:
        for view, k in (("printed", "raw"), ("inserted", "altered")):
            cases = [x for x in records if (x["panel"], x["view"]) == (panel, view)]
            if cases:
                value = totals(cases)
                groups[panel + "/" + view] = value
                score = outcome["panels"][panel]["sign"]["both"]
                assert value["rows"] == score["location"][k]["cases"]
                assert value["counts"]["within"] == score["location"][k]["within"]
                if view == "printed":
                    assert (
                        value["counts"]["complete"]
                        == score["arms"]["point"]["complete"]
                    )
    output = dict(
        plan=plan,
        proof=proof,
        result=pin,
        weights=spec["weights"],
        groups=groups,
        bindings=c.pins(
            [
                d.R / "certificate.py",
                grade.RESULT,
                PLAN,
                PROOF,
                "research/formal/Fovea.lean",
            ]
        ),
        records=c.rows(ROWS, records),
        energy=energy,
        cost=c.cost(clock),
    )
    print("sealed", c.save(REPORT, output), groups)


if __name__ == "__main__":
    run(*sys.argv[1:])
