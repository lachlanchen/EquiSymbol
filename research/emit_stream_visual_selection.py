"""Native, lexical and optical comparison. One invocation, no held answer access."""

from __future__ import annotations
from time import perf_counter
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from base64 import b64encode
from zipfile import ZipFile, ZipInfo
import sys
import torch
import cv2

from radial.stream_selection_base import lexicon, Core, PIN
from radial.stream_visual_selection import ARMS
from radial.stream_visual_answer import Reader
from research import cases_stream_visual_selection as cases
from research import train_stream_visual_selection as learning
from research.stream_legend import sha, read, write
from research.stream_exam_kit import System, save_rows, load_rows
from research.stream_exam_runtime import Evaluation, bounded
from research.stream_foreign_features import resources

ROOT = cases.panel.HERE / "outputs"
FREEZE = cases.panel.OUT / "freeze.json"
HEADS = (*ARMS, "suppressed")
CONTROL = "free"
SCOPE = [
    "research/emit_stream_visual_selection.py",
    "research/cases_stream_visual_selection.py",
    "research/stream_exam_kit.py",
    "research/stream_exam_runtime.py",
    "research/stream_foreign_features.py",
    "radial/stream_visual_answer.py",
    "radial/stream_edges.py",
    "radial/stream_batch.py",
    "radial/stream_factor_code.py",
    "radial/stream_tape.py",
    "radial/stream_exchange.py",
]


PLANNED = "03d90acd3ae9773a8c5ffef3f1e74c3137ad95745300a6351142ffa79c6fa8c5"
PLAN = cases.panel.OUT / "pooling.md"


def record(file, offsets, given, indices, probabilities, decisions):
    """Write only document positions, including known zero cells beyond the right edge."""
    assert len(given) == len(decisions) == len(indices)
    assert len(probabilities) == 1 and probabilities[0].dtype == torch.float32
    rows = probabilities[0].view(len(indices), -1, 96).cpu().numpy()
    for i, (q, p), out, mass in zip(indices, given, decisions, rows, strict=True):
        first, n = (0, len(q)) if p is None else (len(q), len(p))
        assert offsets[i] is None
        z = mass[first : first + n].astype("<f4", copy=False)
        assert abs(float(z.sum(dtype="f8")) - 1) < 2e-5 and out.score == float(z.max())
        assert out.score == float(z[out.left, len(out.visual) - 1])
        offsets[i] = (file.tell(), n)
        file.write(z.tobytes())


def signatures():
    if sha(PLAN) != PLANNED:
        raise ValueError("Unexpected secondary decision plan")
    return {p: sha(p) for p in SCOPE} | learning.pins()


def lineage(forms, fits):
    if set(fits) != set(ARMS):
        raise ValueError("Incomplete arms")
    d = cases.inputs(forms)
    learned = {k: learning.check(k, v) for k, v in fits.items()}
    if len({(x["material"], x["verified"], x["order"]["sha256"]) for x in learned.values()}) != 1:
        raise ValueError("Unmatched training")
    assert learned["optical"]["language"]["weights"] is None
    assert learned["joint"]["language"] == learned["lexical"]["language"]
    return d, learned


def group(d):
    for i, v in enumerate(d):
        assert v["index"] == i
    # Grouped decisions retain every very short request, including literal subjects.
    lengths = [max(r["length"], r["cells"]) for r in d]
    return bounded(lengths, positions=10920, max_batch=32)


def free(d, agent, codec):
    selected = [i for i, r in enumerate(d) if r["prompt"] is not None]
    assert selected == [i for i, r in enumerate(d) if not r["title"] and r["view"] == "typed"]
    q = [d[j]["prompt"] for j in selected]
    assert all(0 < len(t) <= 976 for t in q)
    system = System("chosen", PIN, codec, agent.net, None, "ordinary")
    written = Evaluation(system).free(q, 48)
    return dict(zip(selected, written, strict=True))


def row_zip(j, record, answers, control, archive, seen):
    assert set(answers) == set(HEADS)
    out = {}
    for k, obs in answers.items():
        info = obs.receipt()
        assert info["arm"] == k
        tag = info["surface"]
        if tag not in seen:
            z = ZipInfo(tag + ".eqg")
            archive.writestr(z, obs.packet)
            seen.add(tag)
        out[k] = dict(**info, code=b64encode(obs.edges).decode("ascii"))
    if control is not None:
        out[CONTROL] = control
    return dict(index=j, source=record["source"], question=record["question"], arms=out)


def verify(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Supply the full visual emission seal")
    m = read(FREEZE)
    assert m["bindings"] == signatures() and all(sha(ROOT / name) == s for name, s in m["files"].items())
    d, learned = lineage(m["questions"], m["fits"])
    assert m["weights"] == {k: v["weights"] for k, v in learned.items()}
    rows = list(load_rows(ROOT / "readings.jsonl.gz", m["files"]["readings.jsonl.gz"]))
    assert m["requests"] == len(d) == len(rows)
    for i, (a, b) in enumerate(zip(d, rows, strict=True)):
        assert (
            a["index"] == b["index"] == i
            and a["source"] == b["source"]
            and a["question"] == b["question"]
        )
        assert set(b["arms"]) == set(HEADS) | ({CONTROL} if a["prompt"] is not None else set())
    return d, rows


@torch.inference_mode()
def main(forms, a, b, c):
    start = perf_counter()
    cv2.setNumThreads(1)
    if ROOT.exists() or FREEZE.exists():
        raise FileExistsError("Frozen comparison")
    bindings = signatures()
    fits = dict(zip(ARMS, [a, b, c], strict=True))
    d, training = lineage(forms, fits)
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name():
        raise ValueError("One 4090 required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.76)
    torch.backends.cudnn.allow_tf32 = False
    codec, joint = lexicon()
    readers = {k: Reader(Core.load(k, v, "cuda")[0], codec, joint) for k, v in fits.items()}
    for k, net in readers.items():
        assert net.arm == k
    torch.cuda.synchronize()
    setup = perf_counter() - start
    t = perf_counter()
    control = free(d, readers["joint"].core, codec)
    torch.cuda.synchronize()
    timer = Counter({CONTROL: perf_counter() - t})
    print("free", len(control), round(timer[CONTROL], 3), flush=True)
    rows = [None] * len(d)
    entries = set()
    scored = 0
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp)
        offsets = [None] * len(rows)
        with ZipFile(folder / "answers.zip", "w") as archive, (folder / "posterior.f32").open(
            "wb"
        ) as dump:
            for k, indices in enumerate(group(d), 1):
                now = perf_counter()
                given = [cases.case(joint, d[j]) for j in indices]
                timer["source"] += perf_counter() - now
                results = {}
                for arm in HEADS:
                    layer = readers[arm if arm != "suppressed" else "joint"]
                    t = perf_counter()
                    trace = []
                    values = layer.many(
                        given,
                        suppress=arm == "suppressed",
                        observe=trace.append if arm == "joint" else None,
                    )
                    torch.cuda.synchronize()
                    results[arm] = values
                    timer[arm] += perf_counter() - t
                    if trace:
                        before = perf_counter()
                        record(dump, offsets, given, indices, trace, values)
                        timer["posterior"] += perf_counter() - before
                        trace.clear()
                for w, j in enumerate(indices):
                    assert rows[j] is None
                    rows[j] = row_zip(
                        j, d[j], {r: u[w] for r, u in results.items()}, control.get(j), archive, entries
                    )
                scored += len(indices)
                if k % 32 == 0:
                    print("comparisons", scored, len(d), round(perf_counter() - start, 2), flush=True)
        assert scored == len(rows) and all(rows)
        totals = Counter(k for r in rows for k in r["arms"])
        assert totals[CONTROL] == 1026 and all(totals[k] == 5766 for k in HEADS)
        assert all(offsets)
        write(folder / "locations.json", offsets)
        save_rows(folder / "readings.jsonl.gz", rows)
        files = {p.name: sha(p) for p in sorted(folder.iterdir())}
        cost = resources(start)
        if (
            cost["allocated"] > 21 * 2**30
            or cost["swap"]
            or cost["cgroup_peak"] > 16 * 2**30
            or cost["wall_seconds"] > 10800
        ):
            raise RuntimeError("Outside comparison budget")
        assert bindings == signatures() and lineage(forms, fits) == (d, training)
        folder.rename(ROOT)
    result = dict(
        requests=len(d),
        comparisons=dict(totals),
        unique=len(entries),
        questions=forms,
        fits=fits,
        weights={k: v["weights"] for k, v in training.items()},
        bindings=bindings,
        files=files,
        cost=cost,
        setup=setup,
        seconds=dict(timer),
        control=PIN,
        arithmetic="float32",
        secondary=PLANNED,
        trace_bytes=(ROOT / "posterior.f32").stat().st_size,
    )
    write(FREEZE, result)
    verify(sha(FREEZE))
    print("sealed", sha(FREEZE), result["comparisons"], dict(timer), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
