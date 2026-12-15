"""One sampled origin per update. Restore into the ordinary four-lane model."""

from collections import Counter
from hashlib import sha256
from time import perf_counter
import os
import sys

from safetensors.torch import load_file, save_file
import torch
from radial import stream_lanes as lanes
from radial.stream_glance import Selector
from research import train_stream_parallel as study
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy

POLICY = "5606d035f73f8b385db0c85062497805e5733fb4c33d7feb76e99d1791dab01f"
PARENT = "8c4d3ca54d4798491efd495e1fdfc5bf231e46aa7180fb623eb270ddf1695e1a"
ORDER = "6adc6b6f2c776ab8c4d6eb54215a50fd3e0edd586e269aaa4a1ea0e1f852a323"
MORE = "6cfc961e9cd93fd9572f39b190b27cb3f771d8472d335a861e5cf7a0aeb89591"
PUB = study.PUBLIC.parent / "lanes"
LOC = study.PRIVATE.parent / "lanes"
REG = PUB / "registration.json"
FIT = PUB / "fit.json"
CODE = ("research/train_stream_lanes.py", "radial/stream_lanes.py", "tests/test_stream_lanes.py")


def design():
    assert __debug__ and sha(PUB / "protocol.md") == POLICY and sha(study.REG) == ORDER
    known, _ = study.paths("more")
    assert sha(known) == MORE
    original = read(known)
    assert (
        original["ancestor"] == PARENT
        and original["registration"] == ORDER
        and sha(original["file"]) == original["weights"]
    )
    prior = read(study.REG)
    for f, p in prior["code"].items():
        assert sha(f) == p
    assert prior["total"]["steps"] == original["steps"] == 14830
    p = lanes.phases(14830)
    cfg = lanes.reader().dimensions()
    assert cfg["total"] == 381666 == prior["parameters"]
    return dict(
        policy=POLICY,
        parent=PARENT,
        baseline=MORE,
        order=ORDER,
        code={k: sha(k) for k in CODE},
        steps=len(p),
        phases=sha256(bytes(p)).hexdigest(),
        updates=[p.count(i) for i in range(4)],
        seed=lanes.SEED,
        training=prior["total"],
        dimensions=cfg,
    )


def workload(order, phases):
    assert len(order) == len(phases)
    report = Counter()
    for (lang, t, _, batch), origin in zip(order, phases, strict=True):
        assert t % 4 == 0 and t <= 960
        n = len(batch) * (1 if lang == "en" else 2)
        # Page width includes the three turn markers followed by alignment padding.
        groups = (t + 3 + 3) // 4

        def packed(r):
            return sum(groups + int(s != 0) for s in lanes.offsets(r))

        report.update(
            examples=n, padded=t * n, group_passes=n * packed(origin), control_group_passes=n * packed(0)
        )
        report[f"phase_{origin}"] += n
    return dict(report)


def fit(pin):
    start = perf_counter()
    if not __debug__ or FIT.exists() or sha(REG) != pin:
        raise ValueError("Need a sealed schedule and an unused output")
    with job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        begin_energy = energy(owner.gpus)
        meta = read(REG)
        assert meta == design()
        earlier = study.earlier
        prior = read(study.REG)
        assert prior == study.manifest(prior["compiled"])
        more = read(study.paths("more")[0])
        original = study.Reader.load("shift", PARENT, device=owner.device).layer
        net = lanes.reader()
        net.load_state_dict(original.state_dict(), strict=True)
        signature = earlier.signature(net)
        assert signature == more["initial"] == earlier.signature(original)
        del original
        opt = study.setup(net, owner.device)
        sources = study.prepare(read(study.plan.REPORT), owner.device)
        phases = lanes.phases(meta["steps"])
        work = workload(sources[0], phases)
        assert (
            work["examples"] == meta["training"]["presentations"]
            and work["padded"] == meta["training"]["padded"]
        )
        spec = dict(
            registration=pin,
            ancestor=PARENT,
            arm="lanes",
            initial=signature,
            parameters=381666,
            torch=str(torch.__version__),
            total=meta["steps"],
        )
        root = LOC / "training"
        if root.exists():
            state = earlier.resume(root, net, opt, spec)
        else:
            root.mkdir(parents=True, exist_ok=False)
            state = dict(job=spec, step=0, history=[], runs=[])
        off = i = state["step"]
        session = dict(start=off, invocation=os.environ["INVOCATION_ID"], energy=begin_energy)
        state["runs"].append(session)
        buf = None
        torch.cuda.synchronize()
        begin = clock = perf_counter()
        for i in range(off + 1, len(phases) + 1):
            net.field.origin = phases[i - 1]
            val = study.update("more", net, opt, sources, i)
            buf = val if buf is None else buf + val
            if i % 128 and i != len(phases):
                continue
            metrics = study.measured(buf, i - off)
            now = perf_counter()
            costs = study.guard(start)
            session.update(step=i, seconds=now - begin, resources=costs)
            row = dict(begin=off, step=i, seconds=now - clock, **metrics)
            state["history"].append(row)
            state["step"] = i
            print(
                "lanes",
                i,
                round(metrics["nll"], 5),
                round(metrics["exact"], 5),
                round(row["seconds"], 2),
                flush=True,
            )
            if not i % 1024 or i == len(phases):
                earlier.save(root, net, opt, state)
            write(root / "progress.json", dict(step=i, record=row, job=spec))
            off = i
            clock = now
            buf = None
        net.field.origin = 0
        cursor = read(root / "cursor.json")
        history = state["history"]
        assert history[0]["begin"] == 0 and i == cursor["step"] == meta["steps"] == history[-1]["step"]
        assert all(a["step"] == b["begin"] for a, b in zip(history, history[1:]))
        assert sum(row["questions"] for row in history) == work["examples"]
        assert (
            2 * sum(row["pairs"] for row in history)
            == meta["training"]["cmrc"] + meta["training"]["new"]
        )
        terminal = earlier.signature(net)
        assert terminal == cursor["tensors"] and terminal not in (more["final"], signature)
        weights = root / "weights.safetensors"
        if not weights.exists():
            save_file(earlier.weights(net), str(weights))
        deployed = Selector("shift")
        deployed.load_state_dict(load_file(str(weights)), strict=True)
        assert terminal == earlier.signature(deployed)
        assert weights.stat().st_size == more["bytes"]
        write(
            FIT,
            dict(
                **spec,
                baseline=MORE,
                final=terminal,
                steps=i,
                file=str(weights),
                weights=sha(weights),
                bytes=weights.stat().st_size,
                work=work,
                recovery=sha(root / "cursor.json"),
                checkpoint=cursor["checkpoint"],
                history=history,
                runs=state["runs"],
                train_seconds=sum(x["seconds"] for x in history),
                last_energy=energy(owner.gpus),
                cost=study.guard(start),
            ),
        )
        print(sha(FIT), work, read(FIT)["cost"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        study.data.cpu()
        if REG.exists() or not __debug__:
            raise ValueError("Keep the existing record")
        write(REG, design())
        print(sha(REG), read(REG)["updates"])
    else:
        fit(*sys.argv[1:])
