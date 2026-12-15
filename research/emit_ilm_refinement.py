"""One recorded draft supports two visible emissions at every question."""

from collections import Counter
from itertools import islice
import sys
from time import perf_counter

import torch

from radial.ilm.refinement import Drafts, Refinement, check
from research import issue_ilm_singles as earlier, extract_ilm_refinement as extract
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

data = extract.data
raw = earlier.raw
BASE = data.BASE
LOCAL = data.LOCAL
PANEL = extract.PANEL
HEADS = extract.HEADS
ARMS = (*earlier.ARMS, *HEADS)
GROUPS = (*data.SPLITS, "old_dev", "old_test", "previous")
FREEZE = BASE / "freeze.json"
OUTPUT = LOCAL / "outputs.jsonl.gz"
N = 4096 + 3072
HEAD_PIN = "8252793dc965a4d824f5a5c1182124291c40b7d0b9456393119433ff30e30b22"


def bindings(pin):
    if not __debug__ or pin != HEAD_PIN:
        raise ValueError("Verify derived weights before prediction")
    known = extract.verify(pin)
    return dict(
        heads=pin,
        panel=PANEL,
        study=data.PROTOCOL,
        before=extract.PREVIOUS,
        source=known["bindings"],
        projection={k: v["sha"] for k, v in known["files"].items()},
        code=sha(__file__),
        method="address",
        options=raw.OPTIONS,
    )


def generate_pages(src):
    for doc in data.requests(PANEL):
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


def requests(fresh):
    if fresh:
        yield from generate_pages(raw.plan.Sources())
        return
    r = earlier.authenticated(extract.PREVIOUS)
    for expected, (info, q, _) in zip(earlier.ledger(r), earlier.cases(), strict=True):
        assert all(info[k] == expected[k] for k in info)
        if info["split"] != "previous":
            info = dict(info, split="old_" + info["split"])
        yield info, q, expected["replies"]


def blank():
    return {s: {k: Counter() for k in ARMS} for s in GROUPS}


def wire(q, r):
    result = raw.first.record.write(q.page, r)
    assert raw.first.record.read(q.page, result) == r
    return result


def draw(items, net, heads, times):
    writer, cache = net
    rows = [dict.fromkeys(("original", *HEADS)) for _ in items]
    for batch in raw.first.batch(items):
        pages = [items[j].page for j in batch]
        t = perf_counter()
        view = cache.observe(pages, writer.device)
        drafts = Drafts.predict(
            writer.model, view, maximum=items[batch[0]].limit, width=raw.first.OPTIONS["width"]
        )
        original = drafts.render(pages)
        torch.cuda.synchronize()
        times["base_draft"] += perf_counter() - t
        for j, response in zip(batch, original, strict=True):
            rows[j]["original"] = wire(items[j], response)
        for arm, refiner in heads.items():
            t = perf_counter()
            replies = drafts.render(pages, refiner)
            torch.cuda.synchronize()
            times[arm + "_extra"] += perf_counter() - t
            for j, ans in zip(batch, replies, strict=True):
                rows[j][arm] = wire(items[j], ans)
    return rows


def produce(nets, heads, stats, times, replay):
    done = 0
    for fresh in (True, False):
        asks = requests(fresh)
        while group := list(islice(asks, 96)):
            items = [q for _, q, _ in group]
            rows = draw(items, nets["original"], heads, times)
            if fresh:
                for arm in earlier.fit.ARMS:
                    t = perf_counter()
                    pred = raw.first.evaluate(items, *nets[arm])
                    torch.cuda.synchronize()
                    times[arm] += perf_counter() - t
                    for dst, q, r in zip(rows, items, pred, strict=True):
                        dst[arm] = None if r is None else wire(q, r)
            for (info, q, old), r in zip(group, rows, strict=True):
                alternate = {}
                if old is not None:
                    current = r["original"]
                    history = old["original"]
                    replay["requests"] += 1
                    if current != history:
                        replay["trace_changes"] += 1
                        alternate["computed"] = current
                        if (current or {}).get("answer") != (history or {}).get("answer"):
                            replay["pixel_changes"] += 1
                    r.update(old)
                for arm in ARMS:
                    raw.first.tally(stats[info["split"]][arm], r[arm])
                yield dict(**info, replies=r, **alternate)
            done += len(group)
            print(
                done,
                "/",
                N,
                [
                    round(times[k], 2)
                    for k in ("base_draft", "full_extra", "rank4_extra", "continued", "single")
                ],
                flush=True,
            )
    assert done == N and replay["requests"] == 3072


def ledger(note):
    stats = blank()
    for i, r in enumerate(load_rows(OUTPUT, note["predictions"])):
        k = r["split"]
        if i < 4096:
            split = data.SPLITS[i // 2048]
            j = i % 2048
        elif i < 6144:
            split = GROUPS[2 + (i - 4096) // 1024]
            j = i % 1024
        else:
            split = "previous"
            j = i - 6144
        uid, layout = (j, "selected") if k == "previous" else (j // 2, data.LAYOUTS[j % 2])
        assert (k, r["uid"], r["layout"]) == (split, uid, layout) and set(r["replies"]) == set(ARMS)
        for arm, v in r["replies"].items():
            assert (v is None) == (r["length"] > 4096)
            raw.first.tally(stats[k][arm], v)
        yield r
    assert i + 1 == N and stats == note["events"]


def authenticated(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Signed generation receipt required")
    spec = read(FREEZE)
    if spec["bindings"] != bindings(HEAD_PIN) or sha(OUTPUT) != spec["predictions"]:
        raise ValueError("Changed emission")
    return spec


def opened(spec):
    def source():
        yield from requests(True)
        yield from requests(False)

    for r, (head, q, old) in zip(ledger(spec), source(), strict=True):
        assert all(r[k] == v for k, v in head.items())
        if old is not None:
            assert all(r["replies"][a] == v for a, v in old.items())
        else:
            assert "computed" not in r
        outputs = {
            a: None if v is None else raw.first.record.read(q.page, v) for a, v in r["replies"].items()
        }
        if q.page is not None:
            draft = (
                raw.first.record.read(q.page, r["computed"]) if "computed" in r else outputs["original"]
            )
            for name in HEADS:
                check(draft.decisions, outputs[name].decisions)
        yield head, outputs


def main(pin):
    t = perf_counter()
    if FREEZE.exists() or OUTPUT.exists():
        raise FileExistsError(FREEZE)
    bound = bindings(pin)
    with raw.job(0.7) as gpu:
        assert gpu.world == 1
        first = raw.energy(gpu.gpus)
        learned = earlier.matching(extract.CONTROL, extract.PIN)
        nets = {
            arm: earlier.network(None if arm == "original" else (arm, learned[arm]), gpu.device)
            for arm in earlier.ARMS
        }
        heads = {
            k: Refinement.load(extract.file(k), v, gpu.device) for k, v in bound["projection"].items()
        }
        times = Counter()
        stats = blank()
        replay = Counter()
        torch.cuda.synchronize()
        start = perf_counter()
        print("restored", start - t, flush=True)
        sig = save_rows(OUTPUT, produce(nets, heads, stats, times, replay))
        torch.cuda.synchronize()
        end = raw.energy(gpu.gpus)
        note = dict(bindings=bound, events=stats, predictions=sig)
        assert sum(1 for _ in ledger(note)) == N and bindings(pin) == bound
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
                seconds=times,
                replays=replay,
                device=gpu.usage(),
                board=[first, end],
                preparation=start - t,
                precision=torch.get_float32_matmul_precision(),
            ),
        )
        print("terminal", sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
