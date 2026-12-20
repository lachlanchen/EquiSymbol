"""Hold the page fixed. Cross the two returned locations with their visual vectors."""

from __future__ import annotations

from contextlib import nullcontext
import math
import sys
import torch
from torch.nn import functional as F

from equisymbol.visual_dialogue import (
    prompt,
    network,
    illustration,
    reattach as vis,
    inline as mixed,
    volume,
)
from research.visual_dialogue import common as c, device
from research.visual_library import ledger as old
from . import choose as d, fit, capture, grade, traces

PLAN = d.E / "crossed.md"
PIN = "651a06ce41c2332ad76a5eb806563a29d244a6430e4318db4079db6122d96b6a"


def contrasts(aa, ab, ba, bb):
    """D_ij is log p(a) - log p(b) for address i and appearance j."""
    address = (aa + ab - ba - bb) / 4
    visual = (aa - ab + ba - bb) / 4
    interaction = (aa - ab - ba + bb) / 4
    assert math.isclose(aa - bb, 2 * (address + visual), abs_tol=1e-9)
    assert math.isclose(ab - ba, 2 * (address - visual), abs_tol=1e-9)
    return dict(
        address=address,
        visual=visual,
        interaction=interaction,
        matched=aa - bb,
        exchanged=ab - ba,
        matched_both=aa > 0 > bb,
        exchanged_both=ab > 0 > ba,
    )


def derive(costs):
    def difference(pair):
        a, b = pair
        return b - a

    aa, bb = map(difference, costs[0])
    ab, ba = map(difference, costs[1])
    return contrasts(aa, ab, ba, bb)


def encode(writer, table, labels):
    pen = mixed.Pen(table, ids=writer.ids)
    positions = []
    words = []
    codes = []
    for y in labels:
        ink = traces.supplied_ink(table, y["mark"])
        i = table.receive(ink) - 1
        positions.append(i)
        stroke = mixed.surface.Stroke(mixed.Folio((ink,)), "picture", 1)
        code = writer.ids.feedback(pen.bank, stroke)
        assert code == writer.ids.pictures[i]
        codes.append(code)
        title = " " + y["text"] + chr(10)
        alphabet = pen.bank.index.joint.alphabet
        suffix = []
        for token in alphabet.encode(title):
            event = mixed.surface.Stroke(
                alphabet.action(token).strip_labels(), "word", 1
            )
            assert writer.ids.feedback(pen.bank, event) == token
            suffix.append(token)
        words.append([*suffix, prompt.END])
    assert len(set(positions)) == len(words) == 2 and words[0] != words[1]
    return tuple(positions), [[x] + w for x in codes for w in words]


@torch.inference_mode()
def measure(proc, trunk, writer, page, layout, table, q, labels):
    ask = prompt.Plane.prepare(proc, old.picture(q), prompt.ASK)
    request = illustration.query(proc, ask, page)
    pair, paths = encode(writer, table, labels)
    queries = [request] * 4
    payload, starts, _ = prompt.batch(
        trunk, queries, device=trunk.device, completion=paths
    )
    shape = payload["input_ids"].shape
    # Row t at the supplied mark predicts the first word action, and the
    # final supplied word action predicts the terminal close.
    costs = []
    benchmark = None
    for exchange in (False, True):
        if writer.condition == "address" and exchange:
            costs.append(costs[0])
            continue
        ctx = nullcontext(None)
        if writer.condition == "return":
            weights = vis.area(
                request.ids,
                page.grid,
                layout,
                shape[1],
                False,
                swap=pair if exchange else None,
            )
            ctx = vis.Memory(writer.ids, [weights] * 4, trunk.device).attach(trunk)
        with writer.active(trunk), ctx as mem:
            if mem is not None:
                mem.ids = payload["input_ids"]
            hidden = network.full(trunk, payload).last_hidden_state
            cut = starts[0]
            if benchmark is None:
                benchmark = hidden[:, :cut].clone()
            else:
                assert torch.equal(benchmark, hidden[:, :cut])
            states = torch.cat(
                [
                    h[i : i + len(path) - 1]
                    for h, i, path in zip(hidden, starts, paths, strict=True)
                ]
            )
            count = torch.full((len(states),), len(table.rows), device=states.device)
            scores = writer.readout(trunk, states, count)
            truth = torch.as_tensor(
                [w for p in paths for w in p[1:]], device=states.device
            )
            terms = F.cross_entropy(scores.float(), truth, reduction="none").double()
            values = torch.stack(
                [t.sum() for t in terms.split([len(p) - 1 for p in paths])]
            ).tolist()
            assert all(0 <= x < math.inf for x in values)
            costs.append([values[:2], values[2:]])
            del scores, hidden
    return dict(
        positions=pair,
        codes=[x[0] for x in paths],
        lengths=[len(p) - 1 for p in paths],
        costs=costs,
        contrasts=derive(costs),
    )


def aggregate(rows, pool):
    observations = [x["contrasts"] for x in rows if x["pool"] == pool]
    assert len(observations) == 128
    metrics = {}
    for name in ("address", "visual", "interaction", "matched", "exchanged"):
        d = [x[name] for x in observations]
        metrics[name] = grade.interval(
            [(a + b) / 2 for a, b in zip(d[::2], d[1::2], strict=True)]
        )
        if name in ("matched", "exchanged"):
            metrics[name].update(
                right=sum(x > 0 for x in d),
                ties=sum(x == 0 for x in d),
                reversed=sum(x < 0 for x in d),
                both=sum(x[name + "_both"] for x in observations),
                min_nonzero=min((abs(x) for x in d if x != 0), default=None),
            )
    return metrics


def run(plan, freeze, result):
    start = c.start()
    c.check(PLAN, PIN)
    if plan != PIN:
        raise ValueError("Wrong comparison plan")
    previous = c.read(grade.RESULT, result)
    assert previous["freeze"] == freeze
    c.verify(previous["bindings"])
    c.check(d.W / "grades.jsonl.gz", previous["records"])
    joint, sources, answers = capture.reopen(freeze)
    pins = {
        **previous["bindings"],
        str(grade.RESULT): result,
        str(PLAN): plan,
        **c.pins([d.R / "crossed.py"]),
    }
    info = c.read(d.SOURCE, joint["requests"])
    labels = list(
        c.consume(d.DATA / "references.jsonl.gz", info["files"]["references"])
    )
    assert len(labels) == len(sources) == 128
    arm_results = {}
    gpu = {}
    proc = device.pp.processor()
    with volume.library() as book, device.open_reader(gpu) as trunk:
        for arm in vis.ARMS:
            metadata = fit.check(
                arm, joint["address" if arm == "address" else "appearance"]
            )
            writer = capture.activate(trunk, arm, metadata)
            before = device.tick()
            observations = []
            for index, (x, y) in enumerate(zip(sources, labels, strict=True)):
                assert x["rank"] == y["rank"]
                table = traces.supplied(book, x)
                screen, layout = traces.physical(table)
                page = prompt.Plane.prepare(proc, screen, prompt.PAGE)
                for i in traces.GIVEN:
                    q = x["questions"][i]
                    pair = y["targets"][i]
                    assert q["supplied"] == [r["mark"] for r in pair]
                    previous_views = answers[arm][index]["turns"][i]["views"]
                    for output in previous_views:
                        assert (
                            output["forced"]
                            == output["answer"]["record"]["parts"][0]["mark"]
                            and output["forced"] in q["supplied"]
                        )
                    record = measure(proc, trunk, writer, page, layout, table, q, pair)
                    if arm == "address":
                        assert (
                            record["contrasts"]["interaction"]
                            == record["contrasts"]["visual"]
                            == 0
                        )
                    observations.append(
                        dict(
                            rank=x["rank"],
                            family=x["family"],
                            pool=x["pool"],
                            lang=q["lang"],
                            question=q["question"],
                            **record,
                        )
                    )
                if not (index + 1) % 16:
                    print(arm, index + 1, round(device.tick() - before, 2), flush=True)
            duration = device.tick() - before
            ledger = d.W / (arm + "-crossed.jsonl.gz")
            digest = c.rows(ledger, observations)
            stored = list(c.consume(ledger, digest))
            for row in stored:
                assert row["contrasts"] == derive(row["costs"])
            arm_results[arm] = dict(
                rows=digest,
                seconds=duration,
                metrics={k: aggregate(stored, k) for k in ("sign", "word")},
            )
            del writer
    assert gpu["base"] == metadata["gpu"]["base"]
    useful = all(
        v["visual"]["lower"] > 0 for v in arm_results["return"]["metrics"].values()
    )
    c.verify(pins)
    record = dict(
        bindings=pins,
        release=freeze,
        grade=result,
        arms=arm_results,
        visual=useful,
        seed=grade.SEED,
        draws=grade.REPEAT,
        gpu=gpu,
        cost=c.cost(start),
    )
    print(
        "paired",
        c.save(d.E / "crossed.json", record),
        useful,
        record["cost"],
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
