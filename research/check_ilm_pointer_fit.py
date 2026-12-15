"""Verify weighted approximation by Cholesky transforms of the frozen training moments."""

import sys
from time import perf_counter
import numpy as np
from safetensors.numpy import load_file
from research import train_ilm_pointer as fit
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

OUTPUT = fit.BASE / "calibration.json"


def cholesky(x):
    m = x.astype(np.float64)
    assert np.isfinite(m).all() and np.allclose(m, m.T) and len(m) == m.shape[-1]
    damp = np.trace(m) * 1e-5 / len(m)
    return np.linalg.cholesky(m + np.eye(len(m)) * damp)


def direct(p, q, target, projected):
    # Cholesky coordinates are an orthogonal rotation of the production roots.
    t = p.T @ target @ q
    k = p.T @ projected @ q
    u, s, v = np.linalg.svd(t, full_matrices=False)
    best = (u[:, :4] * s[:4]) @ v[:4]
    norm = np.sum(t**2)
    minimum = np.sum(s[4:] ** 2)
    assert np.isclose(np.sum((best - t) ** 2), minimum, atol=1e-9, rtol=1e-9)
    return dict(
        weighted=float(norm),
        best_tail=float(minimum),
        singular_gap=float(s[3] - s[4]),
        tail=float(np.sum((k - t) ** 2)),
        distance_to_best=float(np.linalg.norm(k - best) / np.linalg.norm(t)),
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    ref = fit.verified(pin)
    f = fit.LOCAL / "moments.safetensors"
    assert sha(f) == ref["moments"]
    moments = load_file(f)
    p, q = cholesky(moments["query"]), cholesky(moments["keys"])
    used = fit.src.pen.Writer.load(fit.src.WRITER, device="cpu").model
    a = used.start.weight.detach().numpy()
    b = used.slots.weight.detach().numpy()[:128]
    first = a.astype("d").T @ b.astype("d")
    w = load_file(fit.old.file("full"))
    end = w["left"].astype("d").T @ w["right"].astype("d")
    registrations = {}
    for tag, summary in ref["files"].items():
        m = load_file(fit.file(tag))
        assert sum(t.size for t in m.values()) == summary["extra"]
        assert all(np.array_equal(w[k], m.pop(k)) for k in ("gate", "offset"))
        if tag == "shared":
            assert not m
            continue
        rule = summary["rule"]
        delta = m[rule + "_left"].astype("d").T @ m[rule + "_right"].astype("d")
        target = end if tag == "replacement" else end - first
        diagnostic = direct(p, q, target, delta)
        if tag != "distilled":
            declared = ref["approximation"][tag]
            assert np.isclose(diagnostic["best_tail"], declared["tail"], rtol=1e-8, atol=1e-8)
            assert np.isclose(diagnostic["tail"], diagnostic["best_tail"], rtol=1e-6, atol=1e-8)
            assert diagnostic["singular_gap"] > 0 and diagnostic["distance_to_best"] < 1e-5
        registrations[tag] = diagnostic
    assert all(t["active"] == ref["decisions"] for t in ref["train_only"].values())
    assert sum(r["updates"] for r in ref["passes"]) == ref["updates"]
    cost = receipt(cg, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        OUTPUT,
        dict(source=pin, code=sha(__file__), moments=ref["moments"], verified=registrations, cost=cost),
    )
    print(sha(OUTPUT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
