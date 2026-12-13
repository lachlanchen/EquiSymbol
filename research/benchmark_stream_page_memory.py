"""Alternate the original page reader with retained public activations, same weights."""

from statistics import median
from time import perf_counter
import sys
import numpy as np

from radial import stream_page_memory as state
from radial import stream_page_writer as serve
from research import replay_stream_page_writer as old
from research.stream_neighbor_sources import sha, read, write, cpu, receipt

PUB = old.source.PUB / "reuse"
RULE = "b3d9fedd190919632e6937f23197fbdfd25014eecc93ea3bbd9a3b22ea691cb0"
AUDIT = "ee45e3ad0652e9a9f58ee719fc092c88339cd912b5030f7cda36fa2f3e2195fe"
TESTS = "tests/test_stream_page_memory.py"


def check(p):
    if not __debug__ or not p or sha(old.RESULT) != p or p != AUDIT:
        raise ValueError("Supply the exact first-page CPU replay")
    z = read(old.RESULT)
    assert (
        z["cli"] == sha(serve.__file__) and z["code"] == sha(old.__file__) and z["release"] == serve.READ
    )
    assert sha(PUB / "plan.md") == RULE
    return z


def compare(left, right, joint):
    assert left.ink == right.ink and left.prompt == right.prompt
    assert left.positions() == right.positions() and left.occurrences == right.occurrences
    assert left.source == right.source and left.result.addresses == right.result.addresses
    assert left.result.actions == right.result.actions and left.result.stop == right.result.stop
    a, original = old.check_wire(joint, left.visual)
    b, recovered = old.check_wire(joint, right.visual)
    assert a == b and original == recovered
    drift = np.zeros(4)
    for p, q in zip(left.steps, right.steps, strict=True):
        assert p.index == q.index and p.action == q.action
        dx = [
            abs(p.logp - q.logp),
            abs(p.probability_image - q.probability_image),
            max(abs(u - v) for u, v in zip(p.conditional, q.conditional, strict=True)),
            max(abs(u - v) for u, v in zip(p.field, q.field, strict=True)),
        ]
        drift = np.maximum(drift, dx)
    return original, drift


def changed(wire):
    return wire[:-1] + bytes([wire[-1] ^ 1])


def study(data, reader, previous):
    mem = state.Reuse(reader)
    direct = []
    accelerated = []
    rejected = 0
    spots = []
    worst = np.zeros(4)
    for (p, blob, cases), past in zip(data, previous["measurements"]["direct"]["pages"], strict=True):
        page = reader.read(blob).glyphs
        assert p["source"] == past["source"] and page.fingerprint == p["automatic_hash"]
        ready = perf_counter()
        wire = mem.prepare(page)
        init = perf_counter() - ready
        timings = []
        for (form, cue, prompt, saved, ref, target), oldcase in zip(cases, past["cases"], strict=True):
            i = len(direct)
            question = serve.insert(reader.joint, form, cue)
            if not timings:
                for surface, tape in [
                    (page, changed(wire)),
                    (page, wire[1:]),
                    (page.take(reversed(range(len(page)))), wire),
                ]:
                    try:
                        mem(surface, question, tape)
                    except ValueError:
                        rejected += 1
                    else:
                        raise AssertionError("Accepted altered input")

            def one():
                start = perf_counter()
                x = reader(page, question)
                direct.append(perf_counter() - start)
                return x

            def two():
                start = perf_counter()
                y = mem(page, question, wire)
                accelerated.append(perf_counter() - start)
                return y

            if i % 2:
                a, b = one(), two()
            else:
                b, a = two(), one()
            assert tuple(prompt) == a.prompt and ref["id"] == oldcase["id"]
            assert list(a.result.actions) == saved["actions"]
            digest, err = compare(a, b, reader.joint)
            assert digest == oldcase["raw"]
            worst = np.maximum(worst, err)
            t = dict(
                id=ref["id"],
                direct=direct[-1],
                reuse=accelerated[-1],
                digest=digest,
                errors=err.tolist(),
            )
            timings.append(t)
        spots.append(
            dict(
                source=p["source"],
                setup=init,
                bytes=len(wire),
                size=len(page),
                unique=len(state.unique(page)),
                cases=timings,
                missing=past["missing"],
                direct_first=timings[0]["direct"],
                reuse_first=init + timings[0]["reuse"],
            )
        )
        print(len(direct), median(direct), median(accelerated), worst.tolist(), flush=True)
    assert len(direct) == 141 and rejected == 9 and sum(p["missing"] for p in spots) == 3
    speed = median([d / c for d, c in zip(direct, accelerated, strict=True)])
    overall = sum(direct) / (sum(accelerated) + sum(p["setup"] for p in spots))
    return dict(
        missing=3,
        issued=len(direct),
        prior_correct=previous["measurements"]["direct"]["tally"]["exact"],
        rejected=rejected,
        exact_actions=len(direct),
        exact_images=len(direct),
        direct=median(direct),
        reuse=median(accelerated),
        speed=speed,
        including_setup=overall,
        maxima=dict(zip(("logp", "gate", "posterior", "field"), worst.tolist(), strict=True)),
        eligible=speed >= 2,
        pages=spots,
    )


def run(pin):
    start = perf_counter()
    cg = cpu()
    path = PUB / "timings.json"
    assert not path.exists()
    prior = check(pin)
    records = old.examples(prior["verified"])
    agent, card = serve.Model.load(
        serve.HERE / serve.AGENT,
        expected=serve.NATIVE,
        basis="direct",
        device="cpu",
        books=True,
        with_shelf=False,
    )
    try:
        reader = serve.PageWriter.attach(agent, card)
        result = study(records, reader, prior)
    finally:
        agent.close()
    assert prior == check(pin)
    write(
        path,
        dict(
            plan=RULE,
            inputs=pin,
            script=sha(__file__),
            source=sha(state.__file__),
            tests=sha(TESTS),
            result=result,
            cost=receipt(cg, start),
        ),
    )
    print(sha(path), result["speed"], result["eligible"])


if __name__ == "__main__":
    run(*sys.argv[1:])
