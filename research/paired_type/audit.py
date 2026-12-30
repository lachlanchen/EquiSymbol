"""Restore both trained line networks on the full diagnostic set, before page queries."""

from time import perf_counter
import sys

import numpy as np
import torch
from equisymbol import paired_capture as camera
from . import learning as fit, study as s
from .study import c


def claims(final):
    table = s.read("table", final)
    evidence = {"table": final, "pair": table["other"], "preflight": table["preflight"]}
    pair = s.read("pair", table["other"])
    pre = s.read("preflight", table["preflight"])
    assert pre["qualified"] and pair["preflight"] == table["preflight"]
    evidence["material"] = pre["material"]
    material = s.read("material", pre["material"])
    assert pair["grid"] == table["grid"] == material["files"][fit.m.GRID]
    assert pair["course"] == table["course"] == pre["course"]
    assert pair["parameters"]["shared"] == table["parameters"]["shared"]
    return evidence, {"pair": pair, "table": table}, material


def files(final):
    pins, _, _ = claims(final)
    return [
        *(c.check(s.path(name), value) for name, value in pins.items()),
        s.R / "audit.py",
        s.R / "learning.py",
        "equisymbol/paired_capture.py",
        "equisymbol/stream_camera.py",
        "equisymbol/line_capture.py",
        "equisymbol/paired_type.py",
        "equisymbol/visual_grid.py",
        "tests/test_paired_capture.py",
    ]


def load(x, device):
    name = x["arm"] + ".safetensors"
    net = camera.Camera.load(
        s.file(x, name), x["files"][name], x["arm"], s.W / fit.m.GRID, x["grid"], device
    )
    assert (
        fit.old.code(net.network) == x["state"]
        and fit.parameters(net.network) == x["parameters"]
    )
    assert x["steps"] == fit.TOTAL
    return net


def totals(rows):
    codes = [row["path"] for row in rows]
    y = np.asarray([[len(row["label"]), *row["label"]] for row in rows])
    return fit.compare(codes, y)


@torch.inference_mode()
def check(rep, x, y, meta):
    arm = rep["arm"]
    log = np.load(s.file(rep, arm + ".npy"), allow_pickle=False)
    assert np.isfinite(log).all() and log.shape == (fit.TOTAL, 5)
    np.testing.assert_array_equal(log[:, 0], np.arange(1, len(log) + 1))
    np.testing.assert_array_equal(log[:, 1], [fit.rate(i + 1) for i in range(len(log))])
    sensor = load(rep, "cuda")
    model = sensor.network
    paths = []
    top_err = 0.0
    need = compared = changes = fixed = 0
    for offset in range(0, len(x), 96):
        batch = x[offset : offset + 96]
        root, h = model.read(batch)
        needed = root[..., fit.g.EXT] > root[..., : fit.g.EXT].max(-1).values
        need += int(needed.sum())
        scores, pred = fit.p.joint_choice(root, h, model.refine)
        assert torch.isfinite(scores).all()
        # Check the complete unreduced alphabet, from the same float32 trunk.
        # Recomputing logits on larger matrices may alter low-order bits.
        for a in range(0, len(h), 6):
            slot = root[a : a + 6]
            dense = model.refine.dense(h[a : a + 6])
            classes = torch.cat(
                [slot[..., : fit.g.EXT], slot[..., fit.g.EXT :] + dense], -1
            )
            v, k = classes.max(-1)
            assert torch.isfinite(v).all()
            top_err = max(top_err, float((scores[a : a + 6] - v).abs().max()))
            changes += int((pred[a : a + 6] != k).sum())
            compared += k.numel()
            fixed += int(((k == 0) & ~needed[a : a + 6]).sum())
        paths.extend(pred.cpu().tolist())
    got = []
    for p, k in enumerate(("english", "chinese", "balanced")):
        section = slice(32 * p, 32 * p + 32)
        old = rep["diagnostics"][-1][k]
        new = fit.compare(paths[section], y[section])
        got.append(dict(group=k, rounded=old, restored=new))
    diag = [
        dict(
            index=d["index"],
            unfamiliar=d["typeset"] == 4,
            balanced=d["shuffled"],
            backed=d["fallback"],
            label=v[1 : v[0] + 1].tolist(),
            path=path,
        )
        for d, v, path in zip(meta, y[96:], paths[96:], strict=True)
    ]
    stats = {}
    for name, shuffled in (("passage", False), ("shuffled", True)):
        group = [r for r in diag if r["balanced"] == shuffled]
        assert len(group) == fit.m.EXTRA
        stats[name] = {"both": totals(group)}
        for k, extra in (("earlier_fonts", False), ("held_font", True)):
            part = [r for r in group if r["unfamiliar"] == extra]
            assert len(part) == fit.m.EXTRA // 2
            stats[name][k] = totals(part) | dict(
                fallback=sum(r["backed"] for r in part)
            )
    return dict(
        score=stats,
        practice=got,
        dense=dict(
            frames=compared,
            needed=need,
            direct_blank=fixed,
            max_error=top_err,
            different=changes,
        ),
        seconds=rep["duration"],
        examples=rep["examples"],
        parameters=rep["parameters"],
        weight_bytes=rep["bytes"],
    ), diag


def main(pin):
    t, b = s.begin("restore", *files(pin), gpu=True)
    torch.set_float32_matmul_precision("highest")
    board = s.energy.energy()
    pins, releases, material = claims(pin)
    meta = [r for r in s.rows(material, fit.m.LOG) if r["extra"]]
    assert [r["index"] for r in meta] == list(range(fit.m.N, fit.m.N + 2 * fit.m.EXTRA))
    x, y = fit.arrays(material)
    indices = np.concatenate([fit.section(), np.arange(2 * fit.m.N, len(x))])
    x, y = x[indices], y[indices]
    results, kept = {}, {}
    for arm in s.ARMS:
        start = perf_counter()
        out, rows = check(releases[arm], x, y, meta)
        out["replay_seconds"] = perf_counter() - start
        name = arm + ".optical.jsonl.gz"
        kept[name] = c.rows(s.W / name, rows)
        results[arm] = out
        print(arm, out["score"], out["dense"], flush=True)
    s.finish(
        "restore",
        t,
        b,
        board=board,
        files=kept,
        training=pins,
        releases=results,
        common_bytes=(s.W / fit.m.GRID).stat().st_size,
    )


if __name__ == "__main__":
    main(sys.argv[1])
