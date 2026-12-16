"""Does a trained forecast prefer the correct eight pictures on a fixed page?

Recover the predictor for diagnosis only. This file never samples an answer.
The student's only event is BEGIN. No prefix enters its history.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch

from equisymbol.horizon import Horizon
from radial import stream_visible_reply as language, stream_written_page as page
from radial.stream_folio import Folio
from research.glyph_law import translations as base, emit as original, inputs as src
from research.glyph_law.future import translations as current, emit, engine
from research.stream_legend import read, sha, write

PLAN = "0ff76c21a43f1c51ff31065ad4ec058b58f31597563d22f3c41982f8f5f405f6"
PUBLIC = engine.PUBLIC / "direction"
LOCAL = engine.LOCAL / "direction"
RESULT = PUBLIC / "result.json"
ARMS = emit.VISUAL
SIZE = 8
SAMPLES = 10000
SEED = 8125934
LABELS = ("opus_en", "opus_zh", "flores_en", "flores_zh")


def unit(x):
    mag = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, mag, where=mag != 0, out=np.zeros_like(x, dtype=np.float64))


def dot(x, y):
    return np.sum(x * y, axis=-1)


def metrics(x, y, z, outputs):
    """Linearity removes the component along the anchor in every contrast."""
    a = unit(x)
    correct = unit(y - x)
    b = unit(y - z)
    out = dict(recession=dot(-a, correct), anchor_margin=dot(-a, b))
    peak = 0.0
    for name, forecast in outputs.items():
        u = unit(forecast)
        parallel = dot(u, a)[..., None] * a
        margin = dot(u - parallel, b)
        removed, raw = dot(parallel, b), dot(u, b)
        peak = max(peak, float(np.max(np.abs(raw - margin - removed))))
        out.update(
            {
                name: margin,
                name + "_aligned": dot(u, correct),
                name + "_raw": raw,
                name + "_removed": removed,
            }
        )
    out["ahead-detached"] = out["ahead"] - out["detached"]
    out["ahead-displaced"] = out["ahead"] - out["displaced"]
    assert peak < 1e-12 and all(np.all(np.isfinite(v)) for v in out.values())
    zeros = {
        k: int(np.sum(np.linalg.norm(v, axis=-1) == 0))
        for k, v in {"initial": x, "difference": y - x, "choice": y - z, **outputs}.items()
    }
    return out, dict(peak=peak, zeros=zeros)


def pair(first, second, render):
    """Apply each exclusion before inspecting any state, with a fixed priority."""
    if min(len(first), len(second)) < SIZE:
        return None, "short"
    a, b = (render(q[:SIZE]) for q in (first, second))
    if a is None or b is None:
        return None, "absent"
    if torch.equal(a, b):
        return None, "same"
    return (a, b), "ok"


def choose(prompts, labels, render):
    """A trial covers two reciprocal prompts and one translation direction."""
    groups = {}
    pages = {q["id"]: q for q in prompts}
    assert len(pages) == len(labels) == 2048
    for row in labels:
        label = row["corpus"] + "_" + row["direction"]
        groups.setdefault(label, []).append(row)
    assert set(groups) == set(LABELS)
    jobs = []
    status = []
    for g, label in enumerate(LABELS):
        pool = groups[label]
        assert len({r["key"] for r in pool}) == len(pool) == 512
        if g % 2:
            assert [r["key"] for r in pool] == [r["key"] for r in groups[LABELS[g - 1]]]
        for i in range(256):
            r, s = pool[2 * i : 2 * i + 2]
            pics, reason = pair(r["answer"], s["answer"], render)
            status.append(dict(group=g, unit=i, ids=[r["id"], s["id"]], reason=reason))
            if pics is not None:
                for j, t in enumerate((r, s)):
                    jobs.append((g, i, j, pages[t["id"]], pics[j], pics[1 - j]))
    return status, jobs


def painter():
    src.atlas.open_seal(src.BANK)
    labels = load_file(str(src.atlas.TABLE))["labels"]
    ink = src.pictures()
    assert len(ink) == 37729 and ink.dtype == torch.uint8

    def render(text):
        k = torch.tensor([ord(c) for c in text])
        if int(k.max()) >= len(labels):
            return None
        ids = labels[k].long()
        return None if int(ids.min()) < 0 else ink[ids]

    return render


def canvas(ink):
    n, t = ink.shape[:2]
    assert ink.shape == (n, t, 256) and ink.dtype == torch.uint8
    states = torch.zeros(n, t + 1, 3, 256)
    states[:, 1:] = ink[:, :, None].float() / 255
    verbs = torch.full((n, t + 1), language.INK, dtype=torch.long)
    widths = torch.ones_like(verbs)
    verbs[:, 0] = language.BEGIN
    widths[:, 0] = 0
    return language.Canvas(states, verbs, widths)


def check_public(eye, stamps):
    original = Folio(tuple(page.square(bytes(row.tolist())) for row in stamps))
    events = page.reenter(original, dict(format="ink-events/1", events=["stamp"] * len(original)))
    normal = page.feedback(eye, events, "cpu")
    independent = canvas(stamps.unsqueeze(0))
    assert all(torch.equal(x, y[:, 1:]) for x, y in zip(normal, independent, strict=True))
    return original.fingerprint


def authenticate(seal, primary, forecast):
    assert sha(base.RESULT) == primary and sha(current.RESULT) == forecast
    reg, reports = emit.check("translations", seal)
    latest, earlier = read(current.RESULT), read(base.RESULT)
    assert (
        latest["source"] == seal
        and latest["prior"] == primary
        and latest["code"] == sha(current.__file__)
    )
    assert read(emit.sealed("translations"))["prior"] == earlier["source"]
    assert earlier["code"] == sha(base.__file__) == latest["original_code"]
    assert sha(current.LEDGER) == latest["file"] and sha(base.LEDGER) == earlier["file"]
    return reg["translations"], reports


def student(arm, release):
    pen, _ = emit.restore(arm, release, "cpu")
    net = pen.writer.model
    card = pen.card
    assert src.state(net) == card["variant"]
    d = engine.LOCAL / arm
    assert sha(d / "cursor.json") == card["cursor"]
    pointer = read(d / "cursor.json")
    assert pointer["arm"] == arm and pointer["done"] == card["updates"]
    file = d / ("state" + str(pointer["slot"]) + ".pt")
    assert sha(file) == pointer["state"]
    blob = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
    assert blob["history"]["done"] == card["updates"]
    state = blob["net"]
    for key, value in net.state_dict().items():
        assert torch.equal(value, state["student." + key])
    predict = Horizon(net.cfg.width, horizon=SIZE).eval().requires_grad_(False)
    predict.load_state_dict(
        {k[8:]: v for k, v in state.items() if k.startswith("predict.")}, strict=True
    )
    assert src.state_hash(predict) == card["predictor"]["state"]
    return (
        net,
        predict.predictor,
        dict(student=card["weights"], terminal=pointer["state"], predictor=card["predictor"]["state"]),
    )


@torch.inference_mode()
def collect(teacher, students, jobs):
    buffers = {k: [] for k in ("x", "y", "z", *ARMS)}
    validated = {}
    checks = []
    for start in range(0, len(jobs), 16):
        part = jobs[start : start + 16]
        for g, _, speaker, _, real, other in part:
            if g not in validated:
                assert speaker == 0
                pair_pins = [check_public(teacher.camera, v) for v in (real, other)]
                assert pair_pins[0] != pair_pins[1]
                validated[g] = pair_pins
        pages = [original.external.page(q[3]).page for q in part]
        real, other = (canvas(torch.stack([q[j] for q in part])) for j in (4, 5))
        observations = page.observe(teacher.camera, pages, "cpu")
        model = teacher.model
        enc = model.encode(*observations)
        a, _ = model.decode(enc, real)
        b, _ = model.decode(enc, other)
        assert torch.equal(a[:, 0], b[:, 0])
        checks.append(len(part))
        for name, values in zip(("x", "y", "z"), (a[:, 0], a[:, -1], b[:, -1]), strict=True):
            buffers[name].append(values.numpy().copy())
        begin = real.at(0)
        assert (begin.event == language.BEGIN).all() and not begin.width.any() and not begin.ink.any()
        for arm, (net, predict) in students.items():
            now, _ = net.decode(net.encode(*observations), begin)
            assert now.shape == (len(part), 1, 384)
            buffers[arm].append(predict(now[:, 0]).numpy().copy())
    vectors = {k: np.concatenate(v) for k, v in buffers.items()}
    assert all(
        v.dtype == np.float32 and v.shape == (len(jobs), 384) and np.isfinite(v).all()
        for v in vectors.values()
    )
    return vectors, dict(same_initial=sum(checks), public_stamp_pairs=validated)


def describe(p, sim):
    lo, hi = np.quantile(sim, [0.025, 0.975])
    return dict(value=float(p), bounds=[float(lo), float(hi)])


def summary(status, records, *, trials=SAMPLES):
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = {}
    group = {}
    values = {}
    simulations = {}
    for g, label in enumerate(LABELS):
        hist = Counter(r["reason"] for r in status if r["group"] == g)
        assert sum(hist.values()) == 256
        good = np.array([r["reason"] == "ok" for r in status if r["group"] == g])
        assert np.any(good)
        count = hist["ok"]
        if g % 2 == 0:
            draw = rng.integers(256, size=(trials, 256))
            draws[label] = (int(draw[0, 0]), int(draw[-1, -1]))
        denom = good[draw].sum(1)
        if np.min(denom) == 0:
            raise ValueError("An empty direction in a bootstrap replicate")
        table = {}
        for key, arr in records.items():
            obs = arr[: 2 * count]
            records[key] = arr[2 * count :]
            grid = np.zeros(256)
            grid[good] = obs.reshape(count, 2).mean(1)
            p = grid.sum() / count
            simulated = grid[draw].sum(1) / denom
            values.setdefault(key, []).append(p)
            simulations.setdefault(key, []).append(simulated)
            table[key] = dict(
                **describe(p, simulated),
                plus=int((obs > 0).sum()),
                minus=int((obs < 0).sum()),
                ties=int((obs == 0).sum()),
            )
        group[label] = dict(tally=dict(hist), measures=table)
    assert all(not len(a) for a in records.values())
    macro = {k: describe(np.mean(v), np.mean(simulations[k], axis=0)) for k, v in values.items()}
    gate = all(g["tally"].get("ok", 0) >= 128 for g in group.values()) and all(
        macro[k]["bounds"][0] > 0 for k in ("ahead", "ahead-detached", "ahead-displaced")
    )
    return dict(groups=group, draws=draws, macro=macro, passed=gate)


def main(seal, primary, forecast):
    start = perf_counter()
    cg = src.bounds(8, False)
    if RESULT.exists() or LOCAL.exists():
        raise FileExistsError("Keep first latent records intact")
    assert sha(PUBLIC / "protocol.md") == PLAN
    q, reports = authenticate(seal, primary, forecast)
    labels = base.targets(q)
    status, jobs = choose(q, labels, painter())
    teacher = original.restore("shared", reports["shared"]["release"], "cpu")[0].writer
    nets = {}
    states = {}
    for arm in ARMS:
        net, pred, states[arm] = student(arm, reports[arm]["release"])
        nets[arm] = (net, pred)
    prep = perf_counter() - start
    vectors, verified = collect(teacher, nets, jobs)
    forward = perf_counter() - start - prep
    arrays = {k: v.astype(np.float64) for k, v in vectors.items()}
    values, decomposition = metrics(arrays["x"], arrays["y"], arrays["z"], {k: arrays[k] for k in ARMS})
    statistics = summary(status, dict(values))
    LOCAL.mkdir(parents=True)
    write(LOCAL / "status.json", status)
    np.savez(LOCAL / "vectors.npz", **vectors)
    np.savez(LOCAL / "metrics.npz", **values)
    receipts = {k: sha(LOCAL / k) for k in ("status.json", "vectors.npz", "metrics.npz")}
    cost = src.receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    write(
        RESULT,
        dict(
            protocol=PLAN,
            code=sha(Path(__file__)),
            seal=seal,
            original=primary,
            forecast=forecast,
            teacher=reports["shared"]["release"],
            states=states,
            files=receipts,
            verification=verified,
            decomposition=decomposition,
            requests=len(jobs),
            prep=prep,
            forward=forward,
            cost=cost,
            **statistics,
        ),
    )
    print("terminal", sha(RESULT), statistics["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
