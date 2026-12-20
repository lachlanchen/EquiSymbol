"""Single-trunk developer check before comparing the 52 historical requests."""

from pathlib import Path
import sys
import torch

from equisymbol.visual_dialogue import flow, ink, layout, session, surface
from research.visual_dialogue import common as c, capture, device, single

E = c.BASE / "visual-replay"
W = c.HOME / "visual-replay"
R = Path("research/visual_replay")
RULE = "064cce0601e8a3e37a8305bf2b4d2be9fb822990b0521959f4d517af77a06f34"
SINGLE = "d108e9ef19204f9456116b45fce80df7649c7033f520aaddd438c921666406c8"
ARMS = ("untouched", "predict")


def inputs(rules, singles):
    if rules != RULE or singles != SINGLE:
        raise ValueError("Unexpected baseline or protocol")
    old = c.closed("single.json", SINGLE)
    refs = {
        **old["bindings"],
        str(single.STUDY): SINGLE,
        **c.pins([R / "trial.py", c.M / "flow.py", c.R / "single.py"]),
        str(E / "protocol.md"): RULE,
    }
    c.verify(refs)
    info = {
        arm: c.closed(arm + ".json", refs[str(c.E / (arm + ".json"))])
        for arm in ARMS
        if arm != "untouched"
    }
    return old, refs, info


def make(trunk, arm, info, proc, detector):
    update = capture.activate(trunk, arm, info)
    ordinary = session.Model(proc, trunk, detector, delta=update, name=arm)
    initial = device.tick()
    memory = torch.cuda.memory_allocated()
    candidate = flow.Reader(ordinary)
    report = dict(
        build_s=device.tick() - initial,
        graphs=len(candidate.program.graphs),
        additional_live_bytes=torch.cuda.memory_allocated() - memory,
    )
    assert report["graphs"] == len(trunk.language_model.layers) + 1
    return ordinary, candidate, report


def observe(dialogue, q, **kw):
    scores = []

    def inspect(t, score):
        assert t == len(scores)
        scores.append(score.clone())

    y = dialogue.write(q, inspect=inspect, **kw)
    return y, torch.cat(scores)


def compare(a, b):
    x, z = a[0], b[0]
    matched = (
        x.answer.record() == z.answer.record()
        and x.answer.displayed.payload == z.answer.displayed.payload
    )
    u, v = a[1], b[1]
    n = min(len(u), len(v))
    if not n:
        raise ValueError("Empty score trace")
    delta = (u[:n] - v[:n]).abs()
    return dict(
        exact=matched,
        original=len(u),
        candidate=len(v),
        positions=x.prompt_positions,
        reused=x.reused,
        positions_equal=(x.reused, x.prompt_positions)
        == (z.reused, z.prompt_positions),
        n_same=int((delta == 0).sum()),
        comparisons=delta.numel(),
        max_abs=delta.max().item(),
        stop=x.answer.stop,
        packet=c.digest(x.answer.displayed.payload),
        candidate_packet=c.digest(z.answer.displayed.payload),
    )


def interleave(left, right):
    image = layout.png(
        ink.snapshot("Train G402 leaves at seven for Wuhan. Train K300 goes to Suzhou.")
    )
    typed = "Where is train G402 going? Give only the city."
    other = "将这句话翻成英文：我们今天上午看了一本关于语言的书。"
    follow = "When does it leave?"
    poster = layout.png(
        ink.snapshot("What is 28+7? Return only the number.", serif=True, damage=11)
    )
    rows = {}
    with (
        left.stream(image) as a,
        right.stream(image) as b,
        left.stream() as c0,
        right.stream() as d,
    ):

        def one(label, before, after, q, **kwargs):
            u = observe(before, q, **kwargs)
            v = observe(after, q, **kwargs)
            rows[label] = compare(u, v)
            return u[0].answer.complete and v[0].answer.complete

        stopped = one("city", a, b, typed, limit=64, typed=True)
        one("translate", c0, d, other, limit=64, typed=True)
        if stopped:
            one("follow", a, b, follow, limit=64, typed=True, follow=True)
        one("photo", c0, d, poster, limit=48)
        one("second", a, b, typed, limit=64, typed=True)
        assert rows["city"]["packet"] == rows["second"]["packet"]
    return rows


def run(rules, singles):
    time = c.start()
    dst = E / "trial.json"
    if dst.exists():
        raise FileExistsError(dst)
    _, refs, info = inputs(rules, singles)
    gpu = {}
    results = {}
    with device.open_reader(gpu) as trunk:
        proc = device.pp.processor()
        sensor = layout.detector(trunk.device)
        surface.partner()
        for arm in ARMS:
            ordinary, candidate, detail = make(trunk, arm, info, proc, sensor)
            rows = interleave(ordinary, candidate)
            results[arm] = dict(**detail, comparisons=rows)
            print(
                "compared",
                arm,
                detail,
                {k: (v["exact"], v["max_abs"]) for k, v in rows.items()},
                flush=True,
            )
            del ordinary, candidate
    c.verify(refs)
    status = all(
        row["positions_equal"] and row["exact"]
        for group in results.values()
        for row in group["comparisons"].values()
    )
    print(
        "parity",
        status,
        c.save(
            dst,
            dict(
                bindings=refs, passed=status, groups=results, cost=c.cost(time), gpu=gpu
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
