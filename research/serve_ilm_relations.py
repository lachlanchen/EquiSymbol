"""Time the same complete graph workloads on the four optical paths."""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
from radial.ilm import compact_lookup, graph_lookup
from research import verify_ilm_relations as check, emit_ilm_hands as visual
from research.stream_legend import sha, read, write

emit = check.emit
data = emit.data
PUB = data.PUBLIC / "serving"
BASE = data.LOCAL / "graph"
FREEZE = PUB / "freeze.json"
ORDER = ("detached", "native", "qwen", "half")
PROTOCOL = "5e28ae0be6766fa10b72a49f082bcef45a9762b04b0e2002545f2e122e3211d5"
SOURCE = "40c0e94f8a7567ac5f26d561322532ef836a5bebdb1865761cbeeb5257c08c6a"
REPEATS = 8
LAYOUT = dict(single=(1, 64), batch=(256, 2048), base=(256, 6729), extended=(256, 13144))
CODES = [
    Path(__file__),
    Path(compact_lookup.__file__),
    Path(graph_lookup.__file__),
    Path(emit.__file__),
    Path(check.__file__),
    *visual.PROGRAMS,
]


def bind(pin):
    if not __debug__ or sha(check.REPORT) != pin or sha(PUB / "protocol.md") != PROTOCOL:
        raise ValueError("Need external approval by the numerical check")
    audit = read(check.REPORT)
    result = read(check.grade.RESULT)
    assert audit["result"] == SOURCE == sha(check.grade.RESULT)
    assert result["decision"] == audit["decision"] and result["decision"]["optical"] == "native"
    source = emit.validate(result["freeze"])["bindings"]
    return dict(
        protocol=PROTOCOL,
        audit=pin,
        result=SOURCE,
        freeze=result["freeze"],
        preparation=source["preparation"],
        software={str(k.resolve().relative_to(Path.cwd())): sha(k) for k in CODES},
    )


def core(device, table):
    models = {}
    desc = {}
    for arm in ("native", "detached"):
        net = emit.restore("604223-" + arm, fold=arm == "native")
        models[arm] = net.to(device=device, memory_format=torch.channels_last)
    models["half"] = deepcopy(models["native"]).half()
    for arm, m in models.items():
        desc[arm] = emit.fit.counts(m)
    vision, desc["qwen"], sample = visual.extract("qwen", {}, device)
    test = sample(table["base"][:32])
    return models, vision, desc, test


def enroll(table, models, vision):
    times = {}
    paths = {}
    centers = {}
    for label in ("detached", "native", "qwen"):
        entry = {}
        t = perf_counter()

        def native(x):
            return models[label](x.float() / 255.0)

        values = visual.encode(vision if label == "qwen" else native, table, uniform_tail=True)
        entry["encode"] = visual.kernel.measure(t)
        t = perf_counter()
        center = values.mean(0, keepdim=True) if label == "qwen" else None
        mat = visual.kernel.panel(values, center)
        entry.update(
            normalize=visual.kernel.measure(t),
            elements=mat.numel(),
            bytes=mat.numel() * mat.element_size(),
        )
        assert len(values) == len(table)
        times[label] = entry
        paths[label] = mat
        centers[label] = center
    paths["half"] = paths["native"]
    return times, paths, centers


def capture(models, vision, keys, centers, width):
    active = {}
    prep = {}
    for key in ORDER:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        t = perf_counter()
        if key == "qwen":
            engine = graph_lookup.Lookup(vision, keys[key], center=centers[key], graph=True, batch=width)
        else:
            engine = compact_lookup.optical(
                models[key], keys[key], half=key == "half", graph=True, batch=width
            )
        active[key] = engine
        prep[key] = dict(
            seconds=visual.kernel.measure(t), allocated=torch.cuda.memory_allocated() - before
        )
    return active, prep


def test(name, mask, engines, folder, limit):
    width, n = LAYOUT[name]
    assert len(mask) == n
    stats = {}
    first = {}
    for label in ORDER:
        start = perf_counter()
        first[label] = engines[label](mask)
        stats[label] = dict(warm=visual.kernel.measure(start), seconds=[])
        assert first[label].shape == (n,) and first[label].min() >= 0 and first[label].max() < limit
    plan = []
    for j in range(REPEATS):
        t = j % len(ORDER)
        plan.append(ORDER[t:] + ORDER[:t])
        for label in plan[-1]:
            t0 = perf_counter()
            winner = engines[label](mask)
            stats[label]["seconds"].append(visual.kernel.measure(t0))
            assert torch.equal(winner, first[label])
    for k, w in first.items():
        stats[k]["median"] = median(stats[k]["seconds"])
        visual.archive(folder, name + "_" + k, w.cpu().numpy().astype("<i4"))
    print(name, [(k, round(v["median"] * 1000, 3)) for k, v in stats.items()], flush=True)
    return dict(n=n, batch=width, keys=limit, measurements=stats, passes=plan)


@torch.inference_mode()
def measure(device, info, folder):
    _, pages = data.images(info["preparation"])
    table = {n: torch.tensor(x, device=device) for n, x in pages.items()}
    t = perf_counter()
    models, vision, desc, testimony = core(device, table)
    setup = visual.kernel.measure(t)
    timings = {}
    prep = {}
    enrollment = {}
    for group, work in (("base", ("single", "batch", "base")), ("extended", ("extended",))):
        bank = table["base"] if group == "base" else torch.cat([table["base"], table["extra"]])
        queries = torch.cat([table[x] for x in data.PANELS if data.gallery(x) == group])
        assert len(queries) == LAYOUT[group][1]
        enrollment[group], keys, centers = enroll(bank, models, vision)
        engines = None
        last = 0
        for panel in work:
            width, n = LAYOUT[panel]
            if width != last:
                if last:
                    engines = None
                engines, prep[panel] = capture(models, vision, keys, centers, width)
                last = width
            timings[panel] = test(panel, queries[:n], engines, folder, len(bank))
        del engines, keys, centers
    return dict(
        networks=desc,
        sample=testimony,
        restore=setup,
        enrollment=enrollment,
        preparation=prep,
        timings=timings,
    )


def main(pin):
    t = perf_counter()
    fit = visual.training
    fit.check_limit()
    if BASE.exists() or FREEZE.exists():
        raise FileExistsError(BASE)
    b = bind(pin)
    with fit.job(0.72) as gpu, TemporaryDirectory(dir=data.LOCAL) as tmp:
        fit.only_gpu(gpu)
        folder = Path(tmp) / "answers"
        folder.mkdir()
        first = fit.energy(gpu.gpus)
        results = measure(gpu.device, b, folder)
        end = fit.energy(gpu.gpus)
        assert bind(pin) == b
        files = {p.name: sha(p) for p in folder.iterdir()}
        cost = fit.resources(t)
        assert len(files) == len(ORDER) * len(LAYOUT)
        assert cost["allocated"] < 18 * 2**30 and cost["wall_seconds"] < 2700 and not cost["swap"]
        folder.rename(BASE)
        write(FREEZE, dict(bindings=b, **results, files=files, cost=cost, energy_mJ=[first, end]))
        print(sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
