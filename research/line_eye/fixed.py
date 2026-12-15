"""Measure an authenticated binary32 registry against repeated image encoding."""

import sys
from time import perf_counter
from statistics import median
from subprocess import run as child, PIPE

import torch

from equisymbol import registry, vision
from research.emit_stream_inline import cpu, receipt
from research.line_eye import run, serving, train
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows


PLAN = "9ff9dcd9a1e311cc5581d36974e77058add7b9824462c8f6e67351cf379a101c"
ROOT = run.data.PUBLIC / "index"
FOLDER = run.data.LOCAL / "index"
SAVE = FOLDER / "press-f32.safetensors"
NOTE = ROOT / "result.json"


def invoke(folder, raw, index):
    out = folder / ("registry" if index else "rebuilt")
    opts = ["--index", str(SAVE), "--index-sha256", index] if index else []
    t = perf_counter()
    proc = child(
        [sys.executable, "-m", "equisymbol.vision", str(raw), "--output", str(out), *opts],
        stdout=PIPE,
        text=True,
        timeout=200,
        check=True,
    )
    seconds = perf_counter() - t
    doc = out / "result.json"
    assert proc.stdout.strip() == str(doc)
    d = read(doc)
    assert d.pop("index", None) == index
    assert d["source"] == sha(raw) and d["weights"] == vision.PREDICT[1] and d["match"]
    assert all(sha(out / name) == digest for name, digest in d["files"].items())
    return d, dict(seconds=seconds, manifest=sha(doc), files=d["files"])


def payload(observation):
    return {k: v for k, v in observation.items() if k not in serving.TIMES}


def experiment(pin):
    t0 = perf_counter()
    root = cpu()
    if NOTE.exists() or FOLDER.exists():
        raise FileExistsError("Keep the first measurement")
    if sha(serving.NOTE) != pin or sha(ROOT / "protocol.md") != PLAN:
        raise ValueError("Supply the prior CPU replay and original plan")
    summary = read(serving.NOTE)
    assert sha(serving.__file__) == summary["source"] and sha(vision.__file__) == summary["interface"]
    assert sha(run.NOTE) == summary["observations"]
    assert sha(vision.PREDICT[0]) == summary["fits"]["predict"]["binary"]
    pages = serving.panel()
    records = {
        r["position"]: r
        for r in load_rows(serving.LOCAL / "checks.jsonl.gz", summary["check_ledger"])
        if r["method"] == "predict"
    }
    assert len(pages) == 62 and set(pages) == set(records)
    FOLDER.mkdir()
    t = perf_counter()
    key = registry.compile_index(SAVE)
    setup = dict(prepare=perf_counter() - t)
    t = perf_counter()
    reference = run.press()
    setup["press"] = perf_counter() - t
    assert reference.fingerprint == train.REF
    t = perf_counter()
    slow = run.alphabet(reference)
    setup["rebuilt"] = perf_counter() - t
    t = perf_counter()
    table = registry.Registry(SAVE, key, reference=reference)
    setup["registry"] = perf_counter() - t
    assert slow.slots == table.slots == tuple(range(28533))
    assert torch.equal(slow._vectors.view(torch.uint8), table._vectors.view(torch.uint8))
    assert torch.equal(slow._ok, table._ok)
    assert table.vector_bytes == slow.vector_bytes == 28533 * 64 * 4
    eye = run.LineReader(*vision.PREDICT, reference=reference, index=table)
    cells = 0
    hits = 0
    chosen = {}
    print("setup", key, setup, flush=True)
    with run.Dictionary(run.former.DIR) as bank:
        reader = run.library(bank)
        for j, (s, png) in pages.items():
            r = records[j]
            assert all(r[k] == v for k, v in s.items())
            rec = serving.Retain(eye)
            row = serving.normalize(run.measure(reader, rec, s["cohort"], png))
            assert payload(row) == payload(r["view"]), (j, serving.compare(row, r["view"]))
            if rec.q is not None:
                cells += serving.rectangles(png, rec.q)
                hits += sum(v.optical is not None for v in rec.z.hits)
            chosen.setdefault(s["cohort"], (j, png))
    print("verified", len(pages), cells, hits, flush=True)
    samples = []
    for i, c in enumerate(run.COHORTS):
        folder = FOLDER / c
        folder.mkdir()
        j, data = chosen[c]
        src = folder / "input.png"
        src.write_bytes(data)
        by = {}
        baseline = None
        for arm in ("registry", "rebuilt") if i == 1 else ("rebuilt", "registry"):
            d, by[arm] = invoke(folder, src, key if arm == "registry" else None)
            if baseline is None:
                baseline = d
            assert d == baseline
            assert d["files"] == summary["fresh"][c]["full"]["files"]
            print(c, arm, by[arm]["seconds"], flush=True)
        samples.append(dict(cohort=c, position=j, source=sha(src), order=list(by), timing=by))
    med = {k: median(r["timing"][k]["seconds"] for r in samples) for k in by}
    assert sha(SAVE) == key and sha(serving.NOTE) == pin
    cost = receipt(root, t0)
    assert cost["seconds"] < 1800 and cost["swap_bytes"] == 0
    write(
        NOTE,
        dict(
            plan=PLAN,
            prior=pin,
            code=sha(__file__),
            implementation=sha(registry.__file__),
            interface=sha(vision.__file__),
            press=train.REF,
            encoder=registry.DEFAULT[1],
            index=key,
            bytes=SAVE.stat().st_size,
            vector_bytes=table.vector_bytes,
            preparation=setup,
            identical_tensor=True,
            identical_pages=len(pages),
            checked_cells=cells,
            matched_cells=hits,
            cold=samples,
            median=med,
            eligible=med["registry"] < med["rebuilt"],
            cost=cost,
        ),
    )
    print(med, cost, sha(NOTE), flush=True)


if __name__ == "__main__":
    experiment(*sys.argv[1:])
