"""Check identity and clocks on original public photographs."""

from pathlib import Path
import sys
from time import perf_counter

import torch
from equisymbol import coupled
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, answer_region as masks, reading_notebook
from radial.ilm.tokens import lexicon
from research.follow_ink import machine
from research.reading_desk import study as prior
from research.printed_address import product as example
from research.visual_dialogue import common as c

R = Path("research/coupled_reading")
A = c.BASE / "coupled-reading"
T = c.BASE / "printed-address"
P = "ae721c321210dab70fb7bdcee19909ec2fcb15f9b463234cbeda2a9fc6e8c35e"
OLD = "b12ead5b84e98477ed68cc30bcfabe9403519b985ca8da41970d4a49ff3a5b6d"
AREA = "8ee638e007b6b0955786883c4ac132eb050db509e322ede3041f81c0361dabd6"
IMAGES = "16064b5fe26632f38fdeea0249f251c2c018175ba1568f956cbffc4fe7855f25"
PAGES = "3f7dfd26acf4aec06ad819f2b0eacef015ab7bec41d1148671855597de5c3bc6"
DESK = "6837259cbfe012619751270a67f9090befe540bcd7cb06fc9f7270422cc60145"
OUT = A / "same.json"


def bind():
    signed = {
        str(f): k
        for f, k in (
            (A / "protocol.md", P),
            (T / "product.json", OLD),
            (c.BASE / "regional-evidence/product.json", AREA),
            (T / "examples.json", IMAGES),
            (prior.A / "pages.json", PAGES),
            (prior.A / "browser.json", DESK),
        )
    }
    c.verify(signed)
    pubs = c.read(T / "product.json", OLD)
    extras = c.read(c.BASE / "regional-evidence/product.json", AREA)
    return (
        signed
        | pubs["bindings"]
        | extras["bindings"]
        | c.pins(
            [
                R / "check.py",
                R / "__init__.py",
                example.s.R / "product.py",
                "research/reading_desk/study.py",
                "research/follow_ink/machine.py",
                "equisymbol/coupled.py",
                "equisymbol/reading_desk.py",
                "equisymbol/read_region.py",
                c.M / "reading_notebook.py",
                c.M / "regional_evidence.py",
                c.M / "network.py",
                "evidence/stream-v1/sightline/article.png",
            ]
        )
    )


def separate(app, q, page):
    with app._gate.turn(ink=True):
        return app._area.ask(q, page=page), app._word.ask(q, page=page)


def ticket(area, word):
    """Check the physical mark, spelling, site probabilities, footprint and question."""
    answer = word.answer
    assert (
        area.answer.record() == answer.record()
        and area.answer.displayed.payload == answer.displayed.payload
    )
    assert area.answer.raw == answer.raw
    a = area.reading
    page = word.reply.turn.page.picture()
    assert ink.visual_hash(a.reply.turn.page.picture()) == ink.visual_hash(page)
    estimate = a.estimate
    mask = masks.expand(estimate.mask, page.size)
    cell = word.crop.ink.cells[0]
    assert page.crop(tuple(word.bounds)).convert("RGBA").tobytes() == cell.rgba
    assert Carrier.receive(lexicon(), word.crop.payload).ink == word.crop.ink
    assert word.reply.turn.question.glyphs == a.reply.turn.question.glyphs
    return dict(
        answer=answer.record(),
        bounds=word.bounds,
        mark=cell.digest,
        question=word.reply.turn.question.glyphs.fingerprint,
        source=ink.visual_hash(page),
        stopped=answer.stop,
        raw=answer.raw.fingerprint,
        response=c.digest(answer.displayed.payload),
        crop=c.digest(word.crop.payload),
        area=int(mask.sum()),
        mask=c.digest(mask.tobytes()),
        shape=list(mask.shape),
        grid=list(estimate.mask.shape),
        scores=c.digest(estimate.probability.tobytes()),
        sense=a.weights,
        point=word.digest,
    )


def timed(app, q, page, fused):
    before = machine.now()
    if fused:
        item = app.inspect(q, page=page)
        pair = item.area, item.word
    else:
        pair = separate(app, q, page)
    elapsed = machine.now() - before
    return ticket(*pair), elapsed


def sequence(app, trials, images):
    x = trials[0]
    q = x["ask"]
    page = images[x["image"]]
    a = app.inspect(q, page=page)
    expected = ticket(a.area, a.word)
    old = separate(app, q, page)
    assert ticket(*old) == expected
    # Check the ordinary file interface and previews as well as the timed live result.
    record, files = a.export()
    region_meta, region = old[0].export()
    word_meta, word = old[1].export()
    assert files == region | word and record["selection"] == word_meta["selection"]
    assert record["region"] == region_meta["region"]
    checks = restoration(app, q, page)
    return dict(files=record["files"], first=expected, restoration=checks)


def restoration(app, q, picture):
    questions = c.read(prior.A / "pages.json", PAGES)["cases"]["ask"]["table"]
    table = Path("evidence/stream-v1/sightline/article.png").read_bytes()

    class Cancelled(Exception):
        pass

    def abort(t, action):
        raise Cancelled

    def summary(x):
        return x.reply.answer.record(), x.reply.turn.result.reused

    def run(mix):
        session = app.conversation()
        first = summary(session.ask(questions[0], page=table, document=True))
        state = session._history._state
        if mix:
            try:
                app.inspect(q, page=picture, before_feedback=abort)
            except Cancelled:
                pass
            else:
                raise AssertionError("Callback never ran")
            assert not app._gate.active and not app._gate.delta.in_use
            _ = app.inspect(q, page=picture)
            assert state is session._history._state
            assert not app._gate.active and not app._gate.delta.in_use
        second = summary(session.ask(questions[1], follow=True, limit=48))
        assert second[1] > 0
        session.forget()
        assert session._history.storage() == reading_notebook.memory(None, None)
        return first, second

    reader = app._gate.base

    def hooks():
        return [tuple(m._forward_hooks.keys()) for m in reader.net.model.modules()]

    base = hooks()
    reference = run(False)
    mixed = run(True)
    assert base == hooks() and reference == mixed
    return dict(
        control=reference,
        interleaved=mixed,
        restored=True,
        interrupted=True,
        first_hooks=sum(map(len, base)),
    )


def measure(app, trials, images):
    old = c.read(T / "product.json", OLD)
    samples = []
    calls = {}
    ratios = []
    equal = {}
    for loop in range(3):
        start = len(samples)
        for i, x in enumerate(trials):
            k = x["key"]
            # File access precedes both intervals. Each command receives the exact same bytes.
            raw = images[x["image"]]
            order = ("shared", "two") if (i + loop) % 2 == 0 else ("two", "shared")
            digests = {}
            sample = dict(loop=loop, key=k, first=order[0])
            for mode in order:
                s, elapsed = timed(app, x["ask"], raw, mode == "shared")
                sample[mode] = elapsed
                digests[mode] = s
            assert digests["shared"] == digests["two"]
            row = digests["shared"]
            assert calls.setdefault(k, row) == row
            rec = old["items"][k]
            equal[k] = dict(
                answer=row["answer"] == rec["reply"],
                source=row["source"] == rec["source"],
                box=row["bounds"] == rec["box"],
                crop=row["mark"] == rec["mark"],
            )
            samples.append(sample)
            if (i + 1) % 6 == 0:
                print(loop + 1, i + 1, "of", len(trials), flush=True)
        ratios.append(ratio(samples[start:]))
    return dict(
        samples=samples, items=calls, earlier=equal, passes=ratios, total=ratio(samples)
    )


def ratio(samples):
    two = sum(r["two"] for r in samples)
    shared = sum(r["shared"] for r in samples)
    return dict(n=len(samples), shared_s=shared, separate_s=two, speed=two / shared)


def main(plan):
    t = c.start()
    assert plan == P and not OUT.exists()
    b = bind()
    c.verify(b)
    cases, src = example.acquire(IMAGES)
    images = {k: p.read_bytes() for k, p in src.items()}
    trials = cases["examples"]
    assert len(trials) == 24 and len(images) == 3
    begin = machine.sample(0)
    t0 = perf_counter()
    with coupled.opened() as app:
        load = machine.now() - t0
        model = app.about
        assert model["inspection_weights"] == app._ink.about["adapter_sha256"]
        start = machine.sample(0)
        warm = sequence(app, trials, images)
        warm_end = machine.sample(0)
        report = measure(app, trials, images)
        last = machine.sample(0)
        gpu = dict(
            load_s=load,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            session_j=machine.consumed(warm_end, last),
            whole_board_j=machine.consumed(begin, last),
            samples=[begin, start, warm_end, last],
        )
    assert len(report["samples"]) == 72 and len(report["earlier"]) == 24
    c.verify(b)
    pin = c.save(
        OUT,
        dict(
            stage="same",
            bindings=b,
            model=model,
            gpu=gpu,
            warm=warm,
            measurements=report,
            passed=True,
            cost=c.cost(t),
        ),
    )
    print("same", pin, report["total"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
