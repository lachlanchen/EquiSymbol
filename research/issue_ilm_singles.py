"""Matched free calls on held image editions and old visual visits, before label access."""

from collections import Counter
from itertools import islice
import sys
from time import perf_counter
import torch

from radial.ilm import singles
from research import train_ilm_singles as fit, emit_ilm_library as earlier, emit_stream_renderings as raw
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

data = fit.data
BASE = fit.BASE
LOCAL = fit.LOCAL
ARMS = ("original", *fit.ARMS)
FREEZE = BASE / "freeze.json"
OUTPUT = LOCAL / "outputs.jsonl.gz"
PRIOR = "18168d4cc42a2c18d2a733e39b4984a74a5b34fef70a1697875f74c481c04e69"
CODE = "research/issue_ilm_singles.py"


def matching(a, b):
    control = fit.verified(a, "continued")
    single = fit.verified(b, "single")
    for key in (
        "assets",
        "compiler",
        "base_weights",
        "base_parameters",
        "initial",
        "untouched",
        "trainable",
        "names",
        "updates",
    ):
        if control[key] != single[key]:
            raise ValueError("Mismatched training assets or initialization")
    assert control["initial"] != control["terminal"] != single["terminal"] != control["initial"]
    for x, y in zip(control["passes"], single["passes"], strict=True):
        assert all(
            x[k] == y[k]
            for k in ("order", "epoch", "requests", "steps", "eligible", "sources", "actions")
        )
        assert x["converted"] == 0 and y["converted"] == y["eligible"] > 0
    return dict(continued=control["terminal"], single=single["terminal"])


def bind(a, b):
    state = matching(a, b)
    return dict(
        code=sha(CODE),
        protocol=data.PROTOCOL,
        cohort=fit.PANEL,
        continued=a,
        single=b,
        heads=state,
        prior=PRIOR,
        options=raw.OPTIONS,
        method="address",
    )


def generate_pages(src):
    for doc in data.requests(fit.PANEL):
        pages = {k: data.unpack(src.joint, v["wire"], v["page"]) for k, v in doc["pages"].items()}
        for offset, q in enumerate(doc["questions"]):
            uid = doc["ordinal"] * 4 + offset
            assert offset == q["language"] * 2 + q["reverse"]
            user = data.unpack(src.joint, q["wire"], q["source"])
            for layout in data.LAYOUTS:
                v = pages[layout]
                token = f"{doc['split']}/{uid}/{layout}"
                info = dict(
                    split=doc["split"],
                    uid=uid,
                    layout=layout,
                    length=6 + len(user) + len(v),
                    question=user.fingerprint,
                    page=v.fingerprint,
                )
                joined = raw.plan.app.illustrated(user, v, src.joint) if info["length"] <= 4096 else None
                yield info, raw.plan.Question(token, 128, joined, info["length"]), None


def cases():
    src = raw.plan.Sources()
    yield from generate_pages(src)
    registry, spec, saved, note = earlier.authenticated(PRIOR)
    assert note["bind"]["visits"] == data.REHEARSAL and spec["fit"] == fit.WRITER

    def selected():
        for i, q in enumerate(earlier.located.questions(src, registry)):
            user = q.page.cells
            v = earlier.located.restore(src.joint, saved[i])
            assert saved[i]["question"] == user.fingerprint and saved[i]["visit"]["status"] == "found"
            info = dict(
                split="previous",
                uid=i,
                layout="selected",
                length=6 + len(user) + len(v),
                question=user.fingerprint,
                page=v.fingerprint,
            )
            joint = raw.plan.app.illustrated(user, v, src.joint)
            yield info, raw.plan.Question(f"{i}/selected", 128, joint, info["length"])

    old = (t for t in earlier.ledger(note, saved) if t["arm"] == "selected")
    for (r, q), row in zip(selected(), old, strict=True):
        assert (row["uid"], row["article"], row["question"]) == (r["uid"], r["page"], r["question"])
        assert row["reply"]["page"] == raw.first.record.original(q.page)
        yield r, q, row["reply"]


def network(pin, device):
    writer = fit.pen.Writer.load(fit.WRITER, device=device)
    if pin:
        arm, digest = pin
        singles.apply(writer.model, fit.files(arm)[1], digest)
        assert data.h(singles.exported(writer.model)) == digest
    return writer, raw.rendering("address", writer)


def produce(nets, stats, times):
    requests = cases()
    done = 0
    while group := list(islice(requests, 96)):
        all_rows = [dict(**header, replies={}) for header, _, _ in group]
        for arm, (writer, cache) in nets.items():
            used = [i for i, (_, _, past) in enumerate(group) if arm != "original" or past is None]
            t = perf_counter()
            preds = iter(raw.first.evaluate([group[k][1] for k in used], writer, cache))
            for dst, (head, q, past) in zip(all_rows, group, strict=True):
                if arm == "original" and past is not None:
                    wire = past
                else:
                    pred = next(preds)
                    wire = None if pred is None else raw.first.record.write(q.page, pred)
                    if pred is not None:
                        assert raw.first.record.read(q.page, wire) == pred
                    times[arm + "_calls"] += int(wire is not None)
                dst["replies"][arm] = wire
                raw.first.tally(stats[head["split"]][arm], wire)
            assert next(preds, None) is None
            torch.cuda.synchronize()
            times[arm] += perf_counter() - t
        done += len(group)
        yield from all_rows
        print(done, "/3072", [(k, round(times[k], 2)) for k in ARMS], flush=True)
    assert done == 3072


def ledger(note):
    stats = {s: {a: Counter() for a in ARMS} for s in (*data.SPLITS, "previous")}
    for j, row in enumerate(load_rows(OUTPUT, note["predictions"])):
        split = ("dev", "test", "previous")[j // 1024]
        i = j % 1024
        uid, layout = (i, "selected") if split == "previous" else (i // 2, data.LAYOUTS[i % 2])
        if (row["split"], row["uid"], row["layout"]) != (split, uid, layout) or set(
            row["replies"]
        ) != set(ARMS):
            raise ValueError("Case order or response conditions changed")
        for arm, v in row["replies"].items():
            assert (v is None) == (row["length"] > 4096)
            raw.first.tally(stats[split][arm], v)
        yield row
    assert j == 3071 and stats == note["events"]


def authenticated(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Both cohorts required")
    note = read(FREEZE)
    original = note["bindings"]
    if bind(original["continued"], original["single"]) != original or sha(OUTPUT) != note["predictions"]:
        raise ValueError("Source or model changed")
    return note


def opened(note):
    for row, (expected, q, past) in zip(ledger(note), cases(), strict=True):
        assert all(row[k] == v for k, v in expected.items())
        if past is not None:
            assert past == row["replies"]["original"]
        yield (
            expected,
            {
                arm: None if wire is None else raw.first.record.read(q.page, wire)
                for arm, wire in row["replies"].items()
            },
        )


def main(a, b):
    t = perf_counter()
    if FREEZE.exists() or OUTPUT.exists():
        raise FileExistsError(FREEZE)
    bindings = bind(a, b)
    cohort = data.authorize(fit.PANEL)
    assert all(cohort["counts"][s]["retained"] == 128 for s in data.SPLITS)
    with raw.job(0.7) as gpu:
        assert gpu.world == 1
        first = raw.energy(gpu.gpus)
        nets = {
            arm: network(None if arm == "original" else (arm, bindings["heads"][arm]), gpu.device)
            for arm in ARMS
        }
        stats = {s: {arm: Counter() for arm in ARMS} for s in (*data.SPLITS, "previous")}
        times = Counter()
        torch.cuda.synchronize()
        start = perf_counter()
        print("restored", start - t, flush=True)
        sig = save_rows(OUTPUT, produce(nets, stats, times))
        torch.cuda.synchronize()
        end = raw.energy(gpu.gpus)
        note = dict(bindings=bindings, events=stats, predictions=sig)
        assert sum(1 for _ in ledger(note)) == 3072 and bind(a, b) == bindings
        cost = raw.resources(t)
        assert (
            cost["wall_seconds"] < 10800
            and cost["allocated"] <= 18 * 2**30
            and cost["cgroup_peak"] <= 16 * 2**30
            and not cost["swap"]
        )
        write(
            FREEZE,
            dict(
                **note,
                cost=cost,
                rendering=times,
                order=list(ARMS),
                device=gpu.usage(),
                board=[first, end],
                preparation=start - t,
                precision=torch.get_float32_matmul_precision(),
            ),
        )
        print("terminal", sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
