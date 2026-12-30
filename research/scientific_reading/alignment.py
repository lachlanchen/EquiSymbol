"""Inspect the offline projections. No changed answer or deployment decision."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load

from equisymbol import article, paper_routes
from equisymbol.optics import press
from radial.stream_folio import Folio, Glyph
from . import grade, study as s, papers, infer
from .study import c

PLAN = "2420f1109a6c7dd11289896de638d0ed1d9643742033126598ae2984fba309ec"
EPS = 1.0e-5
GRID = np.r_[0.0, 2.0 ** np.arange(-14, 15)]
OUTPUT = "diagnosis.jsonl.gz"


def inner_unit(x):
    data = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(data, axis=-1, keepdims=True)
    return data / np.maximum(1.0, norms * (1.0 + 1.0e-14)), float(
        abs(norms - 1.0).max()
    )


def pieces(indices):
    counts = Counter(map(int, indices))
    return np.array([1 / (counts[int(i)] * len(counts)) for i in indices])


def goal(teacher, mask, fields):
    if not mask.any():
        return None
    vec = pieces(fields[mask]) @ teacher[mask]
    norm = float(np.linalg.norm(vec))
    return None if norm <= 1.0e-12 else vec / norm


def weights(fields):
    m = len(fields)
    if not m:
        raise ValueError("Empty evidence")
    out = np.concatenate((np.eye(m), np.full((1, m), 1 / m), pieces(fields)[None, :]))
    assert np.allclose(out.sum(axis=1), 1.0, rtol=0, atol=1.0e-12) and out.min() >= 0.0
    return out


def possible(b, h, T, q, fields, positive):
    """Count rival fields which cannot be safely excluded. Ties are potential misses."""
    others = ~positive
    c = weights(fields[positive])
    # The last two rows are not single-passage directions.
    m = c.shape[0] - 2
    score = c @ b[positive]
    hidden = c @ h[positive]
    rivals = fields[others]
    allowed = np.ones((3, len(rivals)), bool)
    cosine = float(T @ q)
    for j in range(len(c)):
        a = score[j] - b[others]
        v = hidden[j] - h[others]
        local = a - np.linalg.norm(v, axis=1) > EPS
        # Evaluate the full vector norm, not a difference of large nearly equal squares.
        delta = T[None, None, :] - GRID[:, None, None] * v[None, :, :]
        norm = np.sqrt(np.einsum("kij,kij->ki", delta, delta))
        bound = (norm - GRID[:, None] * a[None, :]).min(axis=0)
        blocked = local | (bound + EPS < cosine)
        if j < m:
            allowed[0] &= ~local
            allowed[1] &= ~blocked
        allowed[2] &= ~blocked
    sizes = [len(set(rivals[flags].tolist())) for flags in allowed]
    assert sizes[0] >= sizes[1] >= sizes[2]
    return sizes


def rank(f, h, mask, q):
    values = f + h @ q
    return float(values[mask].max()), values


def outrank(fields, b, h, mask, q):
    peak, values = rank(b, h, mask, q)
    return len(set(fields[(~mask) & (values >= peak)]))


def restore_visible(text, item, z, picture, register):
    if item["failure"]:
        return
    if picture:
        raw = z.read(item["png"])
        assert c.digest(raw) == item["png"]
        data = z.read(item["cuts"])
        assert c.digest(data) == item["cuts"]
        cuts = np.frombuffer(data, "<i4").reshape(item["n"], 6)
        with Image.open(BytesIO(raw)) as im:
            field = Folio(
                tuple(
                    register[k] if k >= 0 else Glyph.from_image(im.crop((x, y, r, b)))
                    for x, y, r, b, k, _ in cuts
                )
            ).strip_labels()
    else:
        field = article.visual.paint(text)
    assert article.visual.stamp(field) == item["ink"]
    # Measurement only. Never a reader source.
    return article.Reading(field, None, None)


def materials(src, item, picture, register, z):
    sheet = [
        restore_visible(data[2], t, z, picture, register)
        for data, t in zip(src["locations"], item["regions"], strict=True)
    ]
    fields = [u["parent"] for u in item["regions"]]
    scanner = article.Document(fields, sheet)
    queries = [
        restore_visible(q["body"], t["query"], z, picture, register)
        for q, t in zip(src["questions"], item["queries"], strict=True)
    ]
    return scanner, queries


def teacher(name, fit):
    k = name + "-analysis.safetensors"
    net = paper_routes.Tower()
    net.load_state_dict(load(s.file(fit, k).read_bytes()), strict=True)
    return net.eval().requires_grad_(False)


def case(model, T, input_, fields, active, hit, other, stored):
    pair, question, vectors = input_
    x, q, h = [torch.from_numpy(r).unsqueeze(0) for r in (pair, question, vectors)]
    value, code, regions = model(x, q, h)
    assert np.array_equal(value.numpy()[0], stored)
    loc = model.local(x * model.scale).squeeze(-1).numpy()[0].astype(float)
    prediction, pd = inner_unit(code.numpy()[0])
    keys, kd = inner_unit(regions.numpy()[0])
    assert np.isfinite(loc).all() and np.isfinite(keys).all()
    if T is None or not hit.any():
        raise ValueError
    use = hit[active]
    f = fields[active]
    h = 3 * keys[active]
    allowed = possible(loc[active], h, T, prediction, f, use)
    actual = outrank(f, loc[active], h, use, prediction)
    assisted = outrank(f, loc[active], h, use, T)
    assert allowed[-1] >= actual
    dot = float(prediction @ T)
    return dict(
        shift=max(pd, kd),
        loss=1.0 - dot,
        advantage=None if other is None else dot - float(prediction @ other),
        limits=allowed,
        forecast=actual,
        with_annotation=assisted,
        output_distance=float(np.max(np.abs(loc + 3 * keys @ prediction - stored))),
    )


def counts(records):
    result = dict(
        total=len(records), available=sum(bool(r["visible"]) for r in records)
    )
    for name in ("predict", "displaced"):
        available = [r[name] for r in records if r[name]]
        if not available:
            result[name] = dict(n=0)
            continue
        values = [x["advantage"] for x in available if x["advantage"] is not None]
        data = dict(
            n=len(available),
            paired=len(values),
            max_norm_deviation=max(x["shift"] for x in available),
            max_score_change=max(x["output_distance"] for x in available),
            loss=float(np.mean([x["loss"] for x in available])),
            advantage=float(np.mean(values)) if values else None,
            prefers=sum(x > 0.0 for x in values),
        )
        for k in (1, 5):
            event = "hit" + str(k)
            data[event] = dict(
                observed=sum(r[event] for r in available),
                conservative=sum(r["forecast"] < k for r in available),
                changed=sum(int(r["forecast"] < k) != r[event] for r in available),
                anchored=sum(r["limits"][0] < k for r in available),
                single=sum(r["limits"][1] < k for r in available),
                joint=sum(r["limits"][2] < k for r in available),
                assisted=sum(r["with_annotation"] < k for r in available),
                gained=sum(
                    r["with_annotation"] < k <= r["forecast"] for r in available
                ),
                lost=sum(r["forecast"] < k <= r["with_annotation"] for r in available),
                disagreements=sum(
                    r["limits"][2] < k and not r[event] for r in available
                ),
            )
        result[name] = data
    return result


@torch.inference_mode()
def take(mode, run, cfg, roster, models, teachers):
    source = s.rows(roster, papers.path("dev"))
    scores = iter(s.rows(cfg, mode + "-" + grade.LEDGER))
    stage = run["stage"]
    register = article.visual.paint(" ").cells + press().cells
    with ZipFile(s.file(run, stage + "/archive.zip")) as z:
        for i, (src, item) in enumerate(
            zip(source, s.rows(run, stage + "/index.jsonl.gz"), strict=True)
        ):
            scanner, q = materials(src, item, mode == "camera", register, z)
            index = scanner.index
            seq = [next(scores) for _ in q]
            selections = [
                index.valid & np.isin(index.position, r["sites"]) for r in seq
            ]
            targets = {}
            for key, net in teachers.items():
                h = net(torch.from_numpy(index.vectors)).numpy().astype(float)
                targets[key] = [
                    goal(h, j, index.position) if w is not None else None
                    for j, w in zip(selections, q, strict=True)
                ]
            for j, question in enumerate(q):
                t = seq[j]
                assert (t["serial"], t["index"], t["id"]) == (i, j, item["id"])
                y = dict(i=i, j=j, visible=t["visible"], mode=mode)
                y.update(dict.fromkeys(teachers))
                if t["visible"]:
                    inputs = scanner.features(question)
                    for key, target in targets.items():
                        if target[j] is None:
                            continue
                        opposite = next(
                            (
                                target[v]
                                for d in range(1, len(q))
                                if target[v := (j + d) % len(q)] is not None
                                and not np.array_equal(selections[j], selections[v])
                            ),
                            None,
                        )
                        raw = z.read(item["queries"][j]["scores"][key])
                        stored = np.frombuffer(raw, "<f4")
                        r = case(
                            models[key],
                            target[j],
                            inputs,
                            index.position,
                            index.valid,
                            selections[j],
                            opposite,
                            stored,
                        )
                        y[key] = r | {k: t["arms"][key][k] for k in ("hit1", "hit5")}
                yield y
            if not i % 25:
                print(mode, i, flush=True)
    assert next(scores, None) is None


def main(pin):
    t, b = s.begin(
        "alignment",
        s.R / "alignment.py",
        s.R / "verify.py",
        s.path("check"),
        s.path("result"),
        c.check(s.A / "alignment.md", PLAN),
        "research/formal/ArticleEvidence.lean",
        s.A / "kernel.json",
        "tests/test_alignment_effect.py",
    )
    assert __debug__
    review = s.read("check", pin)
    assert review["verified"]
    cfg = s.read("result", review["result"])
    stamp, roster, runs = grade.authorized(cfg["seal"])
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    models, h = infer.models(stamp["models"])
    assert h == stamp["roster"]
    goals = {
        k: teacher(k, s.read(k, address))
        for k, address in zip(s.TREATMENTS, stamp["models"], strict=True)
        if k in ("predict", "displaced")
    }
    reports = {}
    rows = []
    for mode, run in runs.items():
        d = list(take(mode, run, cfg, roster, models, goals))
        reports[mode] = counts(d)
        rows.extend(d)
        print(mode, "available", reports[mode]["available"], flush=True)
    files = {OUTPUT: c.rows(s.W / OUTPUT, rows)}
    s.finish("alignment", t, b, review=pin, files=files, measure=reports, verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
