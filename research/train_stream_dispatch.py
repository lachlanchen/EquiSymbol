"""Fit one visual decision, before lookup or reading any reply, to task labels in training."""

from __future__ import annotations
from array import array
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import groupby
from time import perf_counter
import sys
import numpy as np
import orjson
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import log_softmax

from radial.stream_dispatch import ARTIFACT, ARMS, RULE, DIM, row, cells, Gate
from research import train_stream_order as train
from research import stream_excerpt_sources as docs
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_history_pairs import h

PROOF = "c039ff33421a8281a3d33fc4391cc0c03d4754528f359761c75caa118e0ec049"
RECIPE = "df59a59b6a3aafe6439a41a49a20e9294471e669060de9f920f1aee2e12ace94"
MATERIAL = "806c412edb5a4dee4bb269916f61181006a69a1b4cabb00ca1b0f65fb05d9cbe"
PROGRAM = "research/train_stream_dispatch.py"
OUT = ARTIFACT.parent
RULE_FILE = OUT / "design.md"
FILE = OUT / "linear.npy"
CODES = dict(order=0, single=0, field=1, plain=2, fact=2)
DECAY = 0.00005


def binding():
    assert __debug__ and sha(RULE_FILE) == RULE and sha(train.data.FILE) == MATERIAL
    return {
        str(f): sha(f)
        for f in (
            PROGRAM,
            "radial/stream_dispatch.py",
            "radial/stream_folio.py",
            "radial/stream_actions.py",
            "research/stream_mixed_material.py",
            "research/stream_shelf.py",
            "research/stream_excerpt_sources.py",
            RULE_FILE,
            train.audit.OUT,
            train.data.FILE,
            train.RECIPE,
        )
    }


def verified(pin):
    if not pin or sha(ARTIFACT) != pin:
        raise ValueError("Unsealed dispatch")
    v = read(ARTIFACT)
    assert v["rule"] == RULE and v["bindings"] == binding() and v["digest"] == sha(FILE)
    assert not v["cost"]["swap_bytes"] and v["examples"] == 197626 and v["families"] == 33937
    return v


def withheld(family):
    return int.from_bytes(sha256(str(family).encode()).digest()[:8], "big") % 10 == 0


def rows():
    _, _, manifest, _ = train.checked(PROOF, RECIPE)
    assert manifest["requests"] == 197626 and manifest["families"] == 33937
    assert sha(train.data.FOLDER / "links.jsonl.gz") == manifest["assets"]["links.jsonl.gz"]
    with gzip.open(train.data.FOLDER / "links.jsonl.gz", "rb") as f:
        blocks = groupby((orjson.loads(line) for line in f), key=lambda r: r[0])
        i, block = next(blocks)
        for j, (_, page) in enumerate(docs.scan(docs.SHELF / "fit.db")):
            if j < i:
                continue
            assert j == i
            key = h(page.text())
            for row_ in block:
                index, sig, _, task, question, *_ = row_
                assert index == j and sig == key and task in CODES
                yield page.group, question, task
            i, block = next(blocks, (None, None))
            if i is None:
                return
    raise ValueError("Missing training page")


def material():
    joint = docs.language()[1]
    spelling = joint.alphabet.spelling

    @lru_cache(maxsize=32768)
    def token(c):
        return bytes.fromhex(spelling.cell(c).digest)

    indptr = array("i", [0])
    indices = array("i")
    values = array("d")
    targets = []
    keep = []
    families = defaultdict(set)
    tasks = Counter()
    wording = {}
    visual = {}
    distinct = [set(), set()]
    for i, (family, question, task) in enumerate(rows()):
        val = withheld(family)
        families[val].add(family)
        keys = tuple(map(token, question))
        assert keys and len(keys) <= 1024
        if i % 128 == 0:
            assert keys == cells(spelling.render(question.encode()))
        sig = sha256(b"".join(keys)).digest()
        distinct[int(val)].add(sig)
        for d, k in ((wording, sha256(question.encode()).digest()), (visual, sig)):
            d[k] = d.get(k, 0) | (1 << CODES[task])
        tasks[task] += 1
        for b, x in row(keys):
            indices.append(b)
            values.append(x)
        indptr.append(len(values))
        targets.append(CODES[task])
        keep.append(not val)
        if (i + 1) % 50000 == 0:
            print("encoded", i + 1, len(values), flush=True)
    n = len(targets)
    assert n == 197626 and not (families[False] & families[True])
    assert sum(len(s) for s in families.values()) == 33937
    x = csr_matrix(
        (np.frombuffer(values, "d"), np.frombuffer(indices, "i"), np.frombuffer(indptr, "i")),
        shape=(n, DIM + 1),
    )

    def conflicts(d):
        return sum(v not in (1, 2, 4) for v in d.values())

    info = dict(
        families=33937,
        examples=n,
        nnz=int(x.nnz),
        lessons=dict(tasks),
        learning_families=len(families[False]),
        withheld_families=len(families[True]),
        distinct_questions=len(wording),
        distinct_glyph_questions=len(visual),
        multiple_labels=dict(text=conflicts(wording), pixels=conflicts(visual)),
        within_split_shared_visual=len(distinct[0] & distinct[1]),
        alphabet=token.cache_info().currsize,
    )
    return x, np.array(targets), np.array(keep), info


def objective(w, x, y):
    p = log_softmax(x @ w.reshape(x.shape[1], len(ARMS)), axis=-1)
    loss = -p[np.arange(len(y)), y].mean() + DECAY / 2 * (w @ w)
    grad = np.exp(p)
    grad[np.arange(len(y)), y] -= 1
    return float(loss), np.ravel(x.T @ grad) / len(y) + DECAY * w


def learn(x, y):
    w = np.zeros(x.shape[1] * len(ARMS))
    start = perf_counter()
    result = minimize(
        objective,
        w,
        args=(x, y),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 80, "gtol": 1e-8, "ftol": 1e-12},
    )
    if result.status not in (0, 1) or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    log = dict(
        iterations=int(result.nit),
        status=int(result.status),
        message=str(result.message),
        evaluations=int(result.nfev),
        objective=float(result.fun),
        max_gradient=float(np.abs(result.jac).max()),
        seconds=perf_counter() - start,
    )
    return result.x.reshape(x.shape[1], len(ARMS)), log


def evaluate(x, y, w, common):
    orig = x @ w
    logits = x @ w.astype("f4").astype("f8")
    yhat = logits.argmax(1)
    return dict(
        n=len(y),
        correct=int((yhat == y).sum()),
        majority=int((y == common).sum()),
        confusion=np.bincount(3 * y + yhat, minlength=9).reshape(3, 3).tolist(),
        log_loss=float(-log_softmax(logits, axis=-1)[np.arange(len(y)), y].mean()),
        rounded_changes=int((orig.argmax(1) != yhat).sum()),
    )


def main(external):
    t = perf_counter()
    cg = cpu()
    fixed = binding()
    assert external == RULE and not FILE.exists() and not ARTIFACT.exists()
    x, y, keep, info = material()
    print(info, flush=True)
    w, log = learn(x[keep], y[keep])
    print(log, flush=True)
    common = int(np.bincount(y[keep]).argmax())
    tests = {
        label: evaluate(x[idx], y[idx], w, common)
        for label, idx in (("train", keep), ("withheld", ~keep))
    }
    assert binding() == fixed
    np.save(FILE, Gate(w.astype(np.float32)).weights, allow_pickle=False)
    entry = dict(
        bindings=fixed,
        routes=list(ARMS),
        rule=RULE,
        shape=list(w.shape),
        **info,
        parameters=int(w.size),
        majority=ARMS[common],
        decay=DECAY,
        fit=log,
        tests=tests,
        file=str(FILE),
        digest=sha(FILE),
        cost=receipt(cg, t),
    )
    write(ARTIFACT, entry)
    pin = sha(ARTIFACT)
    assert verified(pin) == entry
    Gate.load(pin)
    print("final", pin, tests, entry["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
