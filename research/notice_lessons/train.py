"""One lesson manifest, order and check before the two fixed fits."""

import json
import sys
import torch
from . import study as s
from .study import c
from equisymbol import quote_fit as f, quote_lessons as l


SAMPLES = "lessons.safetensors"


def load(course):
    return l.load(s.file(course, SAMPLES), course["files"][SAMPLES])


@torch.inference_mode()
def restored(lens, data, practice, ignored, typed):
    samples, palette = data
    # Check real typed, longest, and (if admitted) camera lessons after
    # serialisation. Compare the original single-request tensor path.
    first = [0, max(range(typed), key=lambda i: len(samples[i].own))]
    if len(samples) > typed:
        first.extend([typed, len(samples) - 1])
    todo = set(first)
    j = 0
    table = torch.from_numpy(palette)
    matched = []
    with practice.open(encoding="utf-8") as lines:
        for n, line in enumerate(lines, 1):
            if n in ignored:
                continue
            if j in todo:
                spec = json.loads(line)
                page, q = [
                    l.item(practice.resolve().parent, spec[key])
                    for key in ("page", "question")
                ]
                view = lens.open(page).observe(lens.question(q)[0])
                a = l.visual.tensors(view, lens.dictionary, [], "cpu")[0]
                u, b = l.locations(view, a, "cpu")
                x, y, z, m = l.batch([samples[j]], table)
                for k in ("words", "marks", "sizes", "optics", "layout"):
                    assert torch.equal(getattr(a, k), getattr(x, k))
                assert torch.equal(u, y) and torch.equal(b, z)
                assert m[0].tolist() == [
                    list(v) for v in l.labels(view, spec["answers"])
                ]
                matched.append(j)
            j += 1
    assert j == len(samples) and set(matched) == todo
    return matched


def main(stage, pin):
    torch.set_num_threads(1)
    assert stage in ("course", "preflight", *s.MODES)
    old = {"course": "selection", "preflight": "course"}.get(stage, "preflight")
    t, b = s.begin(
        stage, s.R / "train.py", *s.code(), s.path(old), gpu=stage != "course"
    )
    prev = s.read(old, pin)
    assert prev["verified"]
    if stage == "course":
        assert prev["eligible"]
        for k in prev["files"]:
            if k.startswith("print/"):
                s.file(prev, k)
        lens = l.parent()
        practice = s.file(prev, "practice.jsonl")
        out = s.W / SAMPLES
        info = l.encode(lens, practice, out, skip_missing=True)
        typed = prev["counts"]["retained"]
        assert all(typed < j <= typed + 128 for j in info["ignored"])
        assert (
            info["kinds"]["str"] == typed
            and info["active"] + len(info["ignored"]) == typed + 128
        )
        assert info["max_stop"] > 96 and c.sha(out) == info["assets"]
        data = l.load(out, info["assets"])
        matched = restored(lens, data, practice, set(info["ignored"]), typed)
        s.finish(
            stage,
            t,
            b,
            course=info,
            files={SAMPLES: info["assets"]},
            typed=typed,
            printed=info["active"] - typed,
            restored=matched,
            verified=True,
        )
        return
    board = s.energy.energy()
    lens = l.parent()
    if stage == "preflight":
        samples, palette = load(prev)
        table = torch.from_numpy(palette).to("cuda")
        order, order_id = f.steps(samples, s.SEED, 3)
        report = {}
        for mode in s.MODES:
            net, opt, original = f.setup(lens, mode, s.SEED, "cuda")
            probes = f.exercise(samples, net, opt, table, order)
            assert f.signature(net) != original["initial"]
            del net, opt
            net, opt, reset = f.setup(lens, mode, s.SEED, "cuda")
            assert reset == original and not opt.state
            del net, opt
            report[mode] = dict(
                setup=original, checks=probes, order=order_id, reset=True
            )
        s.finish(
            stage,
            t,
            b,
            board=board,
            examples=len(samples),
            steps=len(order),
            course=pin,
            report=report,
            verified=True,
        )
        return
    course = s.read("course", prev["course"])
    data = load(course)
    assert len(data[0]) == prev["examples"]
    folder = s.W / stage
    info, release = f.fit(
        lens,
        data,
        folder,
        mode=stage,
        device="cuda",
        passes=3,
        seed=s.SEED,
        guard=prev["report"][stage],
    )
    assert (
        info["steps"] == prev["steps"]
        and info["merge"]["matched"] == info["merge"]["examples"]
    )
    files = {
        stage + "/" + k: c.sha(folder / k)
        for k in ("loss.npy", "update.safetensors", "fit.json")
    }
    assert files[stage + "/fit.json"] == release
    s.finish(
        stage, t, b, board=board, fit=info, files=files, release=release, verified=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
