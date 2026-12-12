"""Calibrate the frozen sign reader on development data and seal test decisions."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from itertools import islice
import resource
import gzip
import sys
import time
import cv2
import numpy as np
import orjson
import torch
from safetensors.torch import load_file
from scipy.optimize import minimize
from scipy.special import expit

from radial.glyph_pixels import ink_field
from radial.glyph_sign import H, Sign, SignReader, center
from radial.stream_readability import measure, Scores, Selective
from research.stream_heritage import TARGET, TEMP, PUBLIC, original, roster, read, write, sha

OUT = PUBLIC / "selective"
BASE = TARGET / "selective"
PLAN = "d63061afdfd81aa88c73cf026f7716b898c686c00dd1e16978a5fd0a6ecc787c"
TEST = "26ab48058d50c21e4ac46cc2a0b7aec4951e27513ffee8c132778e3c12bcef49"
DEV = "9193256ff6aaf9ed7919ad191369db5c01565795c630ca062fcc8e7cdce4171c"
LOCAL = BASE / "outputs.npz"
LAYER = OUT / "confidence.json"
FIT = OUT / "fit.json"
SEAL = OUT / "freeze.json"
PROGRAM = Path("research/fit_stream_readability.py")


def admission():
    c = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[-1].strip().strip("/")
    q, p = map(int, (c / "cpu.max").read_text().split())
    if (
        q > p
        or int((c / "memory.max").read_text()) > 4 * 2**30
        or int((c / "memory.swap.max").read_text())
    ):
        raise ValueError("Use a 1 CPU, 4 GiB, zero swap cgroup")
    if torch.get_num_threads() != 1 or torch.cuda.is_available():
        raise RuntimeError("Use the single CPU mode")
    cv2.setNumThreads(1)


def costs(t):
    return dict(
        wall=time.perf_counter() - t,
        cpu=time.process_time(),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def authenticate(part, graded=False):
    doc = PUBLIC / (part + ".json")
    if sha(doc) != {"dev": DEV, "test": TEST}[part] or sha(OUT / "plan.md") != PLAN:
        raise ValueError("Unknown earlier experiment")
    info = read(doc)
    inv = read(TEMP)
    model = PUBLIC / "fit.json"
    files = {
        str(OUT / "plan.md"): PLAN,
        str(doc): sha(doc),
        str(model): info["bindings"][str(model)],
        str(TEMP): info["bindings"][str(TEMP)],
        str(TARGET / "sign.safetensors"): read(model)["weights"],
    }
    for k in (part + ".jsonl", part + ".bits", "alphabet.json"):
        files[str(TARGET / k)] = inv["files"][k]
    for k, f in (("predictions", "raw"), ("grades", "grades")):
        if f != "grades" or graded:
            files[str(TARGET / (part + "-" + f + ".jsonl.gz"))] = info[k]
    methods = [
        PROGRAM,
        Path("research/stream_heritage.py"),
        *[
            Path("radial") / (s + ".py")
            for s in ("glyph_sign", "glyph_pixels", "glyph_line", "stream_folio", "stream_readability")
        ],
    ]
    files.update({str(f): sha(f) for f in methods})
    if not all(sha(k) == v for k, v in files.items()):
        raise ValueError("Corrupt binding")
    return files


def restore():
    alphabet = read(TARGET / "alphabet.json")
    net = Sign(len(alphabet))
    net.load_state_dict(load_file(str(TARGET / "sign.safetensors")))
    return SignReader(net, alphabet, read(PUBLIC / "dev.json")["threshold"]).eval()


def images(part):
    # Pass only source addresses and pixels across the inference boundary.
    with (TARGET / (part + ".bits")).open("rb") as inp:
        for r in roster(part):
            yield r["sha"], original(inp, r)


def archive(part, kind, n):
    with gzip.open(TARGET / (part + "-" + kind + ".jsonl.gz"), "rb") as f:
        rows = [orjson.loads(line) for line in islice(f, n)]
    if len(rows) != n or any(x["tag"] not in {"evobc", "obimd", "hanziyuan"} for x in rows):
        raise ValueError("Unexpected drawing sequence")
    if kind == "raw" and any("target" in x or "correct" in x for x in rows):
        raise ValueError("Label in raw data")
    return rows


def extract(eye, part):
    t = time.perf_counter()
    n = read(PUBLIC / (part + ".json"))["history"]["n"]
    rows = archive(part, "raw", n)
    source = images(part)
    output = []
    for i in range(0, n, 48):
        batch = []
        for row in rows[i : i + 48]:
            key, im = next(source)
            if key != row["source"]:
                raise ValueError("Drawing order changed")
            piece = center(ink_field(im))
            if row["admissible"] != (piece is not None and 1 / 3 <= im.height / im.width <= 3):
                raise ValueError("Changed geometric admission")
            batch.append(piece[0] if piece is not None else np.zeros((H, H), np.uint8))
        output.append(measure(eye.encoder, np.stack(batch)))
        if i % 2400 == 0:
            print(part, i, round(time.perf_counter() - t, 2), flush=True)
    if next(source, None) is not None:
        raise ValueError("Truncated test")
    table = Scores(
        *(
            np.concatenate([getattr(batch, k) for batch in output])
            for k in ("matrix", "candidates", "joint", "category")
        )
    )
    label = np.array([eye.letters[k] for k in table.candidates])
    original = np.array([x["labels"][0] for x in rows])
    stable = label == original
    old = np.array([x["confidence"] for x in rows])
    admitted = (old >= eye.threshold) & np.array([x["eligible"] for x in rows])
    metrics = dict(
        n=n,
        seconds=time.perf_counter() - t,
        admitted=int(admitted.sum()),
        changed_winner=int(sum(~stable)),
        changed_category=int(sum(table.category != [x["cls"] for x in rows])),
        original_threshold=eye.threshold,
        max_joint_drift=float(np.max(np.abs(table.joint - old))),
        stable_admission=int(np.sum(stable & admitted)),
    )
    return rows, table, old, stable, admitted, metrics


def groups(targets):
    return np.array(
        [
            int.from_bytes(sha256(("keep-ink-1/" + ch).encode()).digest(), "big") % 3 == 0
            for ch in targets
        ]
    )


def fit(X, y):
    scale = X.std(0).clip(1e-5)
    center = X.mean(0)
    z = (X - center) / scale
    z = np.column_stack((z, np.ones(len(z))))

    def objective(w):
        raw = z @ w
        loss = np.sum(np.logaddexp(0, raw) - y * raw) + 0.5 * np.dot(w[:-1], w[:-1])
        d = z.T @ (expit(raw) - y)
        d[:-1] += w[:-1]
        return loss, d

    result = minimize(
        objective,
        np.zeros(z.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-13, maxiter=1000, gtol=1e-7),
    )
    if not result.success:
        raise ValueError(result.message)
    w = result.x[:-1] / scale
    intercept = result.x[-1] - np.dot(w, center)
    return dict(
        coefficient=w.tolist(), intercept=float(intercept), cuts=dict(probability=None, learned=None)
    ), dict(
        loss=float(result.fun),
        iterations=int(result.nit),
        parameters=len(result.x),
        ridge=1.0,
        max_gradient=float(np.abs(result.jac).max()),
    )


def choose(scores, admitted, correct, unseen):
    """Compute all attainable score cuts. Keep complete tie groups only."""
    take = np.flatnonzero(admitted)
    indexes = take[np.argsort(-scores[take], kind="stable")]
    if not len(indexes):
        return None
    edges = np.r_[scores[indexes][1:] != scores[indexes][:-1], True]
    keep = (
        edges
        & (np.cumsum(correct[indexes]) * 100 >= 95 * np.arange(1, len(indexes) + 1))
        & (np.cumsum(unseen[indexes]) * 10 <= unseen.sum())
    )
    return float(scores[indexes[np.flatnonzero(keep)[-1]]]) if keep.any() else None


def apply(scores, admitted, cut):
    return admitted & (scores >= cut) if cut is not None else np.zeros_like(admitted)


def summarize(accept, right, oov):
    good = int(np.sum(accept & right))
    return dict(
        n=len(right),
        accepted=int(accept.sum()),
        correct=good,
        wrong=int(accept.sum()) - good,
        precision=good / int(accept.sum()) if accept.any() else None,
        available_correct=int(right.sum()),
        unseen=int(oov.sum()),
        false_unseen=int((accept & oov).sum()),
    )


def train():
    if FIT.exists() or LAYER.exists():
        raise FileExistsError(FIT)
    t = time.perf_counter()
    admission()
    sigs = authenticate("dev", True)
    eye = restore()
    rows, f, confidence, stable, eligible, stats = extract(eye, "dev")
    dev = archive("dev", "grades", len(rows))
    if any(
        (a["source"], a["labels"]) != (b["source"], b["labels"]) or b["accept"] != m
        for a, b, m in zip(rows, dev, eligible, strict=True)
    ):
        raise ValueError("Invalid development labels")
    right = np.array([x["correct"] for x in dev])
    unseen = np.array([not x["known"] for x in dev])
    calib = groups([x["target"] for x in dev])
    train = ~calib & eligible & stable
    spec, fit_record = fit(f.matrix[train], right[train])
    choices = {}
    for mode, x, ok in (
        ("learned", Selective(spec).scores(f), eligible & stable),
        ("probability", confidence, eligible),
    ):
        cut = choose(x[calib], ok[calib], right[calib], unseen[calib])
        spec["cuts"][mode] = cut
        choices[mode] = summarize(apply(x[calib], ok[calib], cut), right[calib], unseen[calib])
    if authenticate("dev", True) != sigs:
        raise ValueError("Inputs changed")
    spec.update(
        layout="keep-ink-1", eye=sha(TARGET / "sign.safetensors"), alphabet=sha(TARGET / "alphabet.json")
    )
    write(LAYER, spec)
    write(
        FIT,
        dict(
            bindings=sigs,
            weights=sha(LAYER),
            size=LAYER.stat().st_size,
            fit=fit_record,
            train=summarize(train[~calib], right[~calib], unseen[~calib]),
            calibration=choices,
            thresholds=spec["cuts"],
            extraction=stats,
            costs=costs(t),
        ),
    )
    print("fit", sha(FIT), choices, stats, flush=True)


def emit(pin):
    if SEAL.exists() or LOCAL.exists():
        raise FileExistsError(SEAL)
    t = time.perf_counter()
    admission()
    if sha(FIT) != pin or read(FIT)["weights"] != sha(LAYER):
        raise ValueError("Unapproved fit")
    spec = read(FIT)
    sigs = authenticate("test")
    if any(sha(k) != v for k, v in spec["bindings"].items()):
        raise ValueError("Fit code or development changed")
    eye = restore()
    layer = Selective.load(LAYER, spec["weights"])
    rows, f, confidence, stable, eligible, stats = extract(eye, "test")
    learned = layer.scores(f)
    keep = apply(learned, eligible & stable, layer.cut)
    direct = apply(confidence, eligible, spec["thresholds"]["probability"])
    if authenticate("test") != sigs:
        raise ValueError("Changed inference inputs")
    BASE.mkdir(exist_ok=True, parents=True)
    np.savez(
        LOCAL,
        original=eligible,
        stable=stable,
        learned=learned,
        confidence=confidence,
        keep=keep,
        direct=direct,
        proposals=f.candidates,
        source=np.array([r["source"] for r in rows]),
    )
    write(SEAL, dict(bindings=sigs, fit=pin, ledger=sha(LOCAL), stats=stats, costs=costs(t)))
    print("sealed", sha(SEAL), stats, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        train()
    elif len(sys.argv) == 3 and sys.argv[1] == "test":
        emit(sys.argv[2])
    else:
        sys.exit("fit or test FIT_SHA")
