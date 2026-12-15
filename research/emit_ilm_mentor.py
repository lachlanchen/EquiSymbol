"""Freeze visual outputs and all legal interval scores for all precommitted readers."""

from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter
import sys
import torch
from safetensors.torch import load_file
from radial.stream_glance import Selector
from radial.stream_glance_reader import Reader
from research import emit_stream_parallel as prior, train_ilm_mentor as fit
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

SOURCE = "f1f4381e48105d412c245148f3f753ad706c811a417b47e003671ea79469678c"
NAMES = fit.FITS
FINAL = fit.PUB / "freeze.json"
DEST = fit.PRIVATE / "predictions"
FILES = ("answers.zip", "rows.gz", *(name + ".logits" for name in NAMES))
CODE = ("research/emit_ilm_mentor.py", "research/stream_exam_kit.py", *prior.CODE)


def checked(pin, proofs):
    if not __debug__ or not pin or sha(fit.REG) != pin or sha(prior.FREEZE) != SOURCE:
        raise ValueError("Need the registered training run and original visual cohort")
    meta = read(fit.REG)
    assert meta["protocol"] == fit.PLAN and meta["modes"] == list(fit.MODES)
    assert meta["seeds"] == list(fit.SEEDS) and meta["tensors"]
    assert all(sha(p) == h for p, h in meta["codes"].items())
    assert sha(fit.mentor.REPORT) == meta["teacher"] and sha(fit.PUB / "protocol.md") == fit.PLAN
    source = read(prior.FREEZE)["bindings"]
    assert all(sha(p) == h for p, h in source["code"].items())
    assert source == prior.authenticate(
        source["registration"], source["exposure"], source["shift"], *source["terminals"].values()
    )
    bindings = dict(zip(NAMES, proofs, strict=True))
    records = {k: fit.authenticate(pin, k, v) for k, v in bindings.items()}
    for seed in fit.SEEDS:
        rows = [records[k + "-" + str(seed)] for k in fit.MODES]
        assert len({r["masks"] for r in rows}) == 1
    assert all(r["final"] != r["initial"] for r in records.values())
    return dict(
        registration=pin,
        previous=SOURCE,
        sources=source,
        terminals=bindings,
        code={k: sha(k) for k in CODE},
    )


def restore(pin, name, proof, device):
    record = fit.authenticate(pin, name, proof)
    net = Selector("shift")
    net.load_state_dict(load_file(record["file"]), strict=True)
    assert fit.tools.signature(net) == record["final"] and net.dimensions() == record["parameters"]
    return Reader(net.eval().requires_grad_(False).to(device))


@torch.inference_mode()
def predict(nets, folder):
    original = iter(prior.requests())
    rows = []
    unique = set()
    count = Counter()
    elapsed = Counter()
    start = perf_counter()
    with ExitStack() as z:
        archive = z.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        scores = {k: z.enter_context((folder / (k + ".logits")).open("xb")) for k in NAMES}
        while bundle := list(islice(original, prior.BATCH)):
            items = [dict(**a, arms={}, scores={}) for a, q, p in bundle]
            pairs = [(q, p) for a, q, p in bundle]
            obs = prior.erase(nets[NAMES[0]].observe(pairs), items)
            for name, net in nets.items():

                def capture(view, s, model=name, local=obs, batch=items):
                    assert view is local
                    count["legal"] += prior.base.previous.store_logits(model, scores[model], batch, s)

                t = perf_counter()
                outputs = net.choose(pairs, obs, record=capture)
                elapsed[name] += perf_counter() - t
                for x, (_, p), answer in zip(items, pairs, outputs, strict=True):
                    x["arms"][name] = prior.base.emit_row(answer, name, p, archive, unique)
                    count["returns"] += 1
            rows.extend(items)
            if len(rows) % 256 == 0:
                print("requests", len(rows), round(perf_counter() - start, 2), flush=True)
    assert Counter(r["section"] for r in rows) == prior.STUDIES
    assert all(tuple(r["arms"]) == tuple(r["scores"]) == NAMES for r in rows)
    assert count["legal"] * len(prior.ARMS) == prior.support(rows) * len(NAMES)
    assert count["returns"] == len(rows) * len(NAMES) == 81024
    save_rows(folder / "rows.gz", rows)
    assert set(f.name for f in folder.iterdir()) == set(FILES)
    return dict(
        requests=len(rows),
        distinct=len(unique),
        counts=count,
        including_score_export=elapsed,
        files={f: sha(folder / f) for f in FILES},
    )


def frozen(pin):
    if not __debug__ or not pin or sha(FINAL) != pin:
        raise ValueError("Require the joint prediction freeze")
    doc = read(FINAL)
    auth = doc["bindings"]
    assert tuple(auth["terminals"]) == NAMES
    assert auth == checked(auth["registration"], auth["terminals"].values())
    assert doc["files"] == {k: sha(DEST / k) for k in FILES}
    return doc, load_rows(DEST / "rows.gz", doc["files"]["rows.gz"])


def collect(pin, *proofs):
    start = perf_counter()
    if FINAL.exists() or DEST.exists() or not __debug__:
        raise FileExistsError(DEST)
    torch.set_num_threads(1)
    prior.base.previous.fit.data.lens.numerical()
    with fit.job(0.56) as owner, TemporaryDirectory(dir=fit.PRIVATE) as tmp:
        assert owner.world == 1
        board = fit.energy(owner.gpus)
        b = checked(pin, proofs)
        nets = {name: restore(pin, name, p, owner.device) for name, p in b["terminals"].items()}
        folder = Path(tmp)
        doc = predict(nets, folder)
        assert b == checked(pin, proofs)
        doc.update(bindings=b, board=[board, fit.energy(owner.gpus)], cost=fit.guard(start))
        folder.rename(DEST)
        write(FINAL, doc)
        print(sha(FINAL), doc["requests"], doc["counts"], doc["cost"], flush=True)


if __name__ == "__main__":
    collect(*sys.argv[1:])
