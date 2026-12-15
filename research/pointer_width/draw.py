"""Evaluate fixed-budget corrections using one common draft per page."""

from collections import Counter
from itertools import islice
import sys
from time import perf_counter
import torch

from radial.ilm.refinement import Refinement, check
from research import emit_ilm_refinement as prior, emit_ilm_pointer as smaller
from research.pointer_width import train as fit
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

data = fit.data
raw = prior.raw
BASE, LOCAL = fit.BASE, fit.LOCAL
HEADS = ("full", "narrow", *fit.TAGS)
ARMS = ("original", *HEADS)
GROUPS = (*data.SPLITS, "previous")
FREEZE = BASE / "freeze.json"
OUTPUT = LOCAL / "outputs.jsonl.gz"
EARLIER = "a168e94a84079dc83771ac78b33eac0bfb2c65fd2ef4400de592cad56cccddf6"


def bindings(pin):
    previous = smaller.authenticated(EARLIER)
    learned = fit.verified(pin)
    training = learned["bindings"]
    assert previous["bindings"]["projection"]["distilled"] == training["narrow"]
    assert previous["bindings"]["training"]["controls"]["full"] == training["original"]
    audit = BASE / "calibration.json"
    assert read(audit)["source"] == pin and read(audit)["code"] == sha(
        "research/pointer_width/check_fit.py"
    )
    roster = data.authorize(training["panel"])
    return dict(
        fit=pin,
        calibration=sha(audit),
        panel=training["panel"],
        registration=data.PROTOCOL,
        training=training,
        earlier=EARLIER,
        projection={k: learned["files"][k]["sha"] for k in fit.TAGS},
        families={p: roster["counts"][p]["retained"] for p in data.SPLITS},
        method="address",
        code={
            k: sha(k)
            for k in (
                "research/emit_ilm_pointer.py",
                "research/pointer_width/draw.py",
                "research/emit_ilm_refinement.py",
                "research/issue_ilm_singles.py",
            )
        },
        options=raw.OPTIONS,
    )


def generate_pages(src, panel):
    for doc in data.requests(panel):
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


def history():
    archived = smaller.authenticated(EARLIER)
    saved = (r for r in smaller.ledger(archived) if r["split"] == "previous")
    cases = (z for z in prior.requests(False) if z[0]["split"] == "previous")
    for row, (info, question, _) in zip(saved, cases, strict=True):
        assert all(row[k] == v for k, v in info.items())
        yield (
            info,
            question,
            dict(
                original=row["replies"]["original"],
                full=row["replies"]["full"],
                narrow=row["replies"]["distilled"],
            ),
        )


def blank():
    return {s: {k: Counter() for k in ARMS} for s in GROUPS}


def restrict(row):
    # prior.draw initializes both historical names, even for heads it never runs.
    if "rank4" not in row or row["rank4"] is not None:
        raise ValueError("Unexpected historical response")
    kept = {k: v for k, v in row.items() if k != "rank4"}
    if set(kept) != set(ARMS):
        raise ValueError("Incomplete width comparison")
    return kept


def produce(net, heads, stats, times, replay, panel):
    done = 0
    for asks in (generate_pages(raw.plan.Sources(), panel), history()):
        while group := list(islice(asks, 96)):
            items = [q for _, q, _ in group]
            rows = prior.draw(items, net, heads, times)
            for (info, q, old), r in zip(group, rows, strict=True):
                if q.page is None:
                    assert info["length"] > 4096 and not any(r.values())
                    r = dict.fromkeys(ARMS)
                else:
                    r = restrict(r)
                assert set(r) == set(ARMS)
                if old is not None:
                    replay["requests"] += 1
                    for k in ("original", "full", "narrow"):
                        a, b = r[k] or {}, old[k] or {}
                        replay[k + "_pixels"] += int(a.get("answer") != b.get("answer"))
                        replay[k + "_stop"] += int(a.get("stop") != b.get("stop"))
                        replay[k + "_trace"] += int(a != b)
                for arm in ARMS:
                    raw.first.tally(stats[info["split"]][arm], r[arm])
                yield dict(**info, replies=r)
            done += len(group)
            print(
                "drafts",
                done,
                [round(times[k], 3) for k in ["base_draft"] + [a + "_extra" for a in heads]],
                flush=True,
            )
    assert replay["requests"] == 1024


def size(note):
    return sum(note["bindings"]["families"].values()) * 8 + 1024


def ledger(note):
    stats = blank()

    def expected():
        for split, n in note["bindings"]["families"].items():
            for uid in range(n * 4):
                for layout in data.LAYOUTS:
                    yield split, uid, layout
        for uid in range(1024):
            yield "previous", uid, "selected"

    for r, identity in zip(load_rows(OUTPUT, note["predictions"]), expected(), strict=True):
        k = r["split"]
        assert (k, r["uid"], r["layout"]) == identity and set(r["replies"]) == set(ARMS)
        for arm, v in r["replies"].items():
            assert (v is None) == (r["length"] > 4096)
            raw.first.tally(stats[k][arm], v)
        yield r
    assert stats == note["events"]


def authenticated(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Authenticate both splits")
    spec = read(FREEZE)
    if spec["bindings"] != bindings(spec["bindings"]["fit"]) or sha(OUTPUT) != spec["predictions"]:
        raise ValueError("Changed pointer trial")
    return spec


def opened(spec):
    def source():
        yield from generate_pages(raw.plan.Sources(), spec["bindings"]["panel"])
        yield from history()

    for r, (header, q, _) in zip(ledger(spec), source(), strict=True):
        assert all(r[k] == v for k, v in header.items())
        answers = {
            a: None if v is None else raw.first.record.read(q.page, v) for a, v in r["replies"].items()
        }
        if q.page is not None:
            changed = [check(answers["original"].decisions, answers[a].decisions) for a in HEADS]
            assert all(t == changed[0] for t in changed)
        yield header, answers


def main(pin):
    t = perf_counter()
    if FREEZE.exists() or OUTPUT.exists():
        raise FileExistsError(FREEZE)
    bound = bindings(pin)
    with raw.job(0.7) as gpu:
        assert gpu.world == 1
        first = raw.energy(gpu.gpus)
        net = prior.earlier.network(None, gpu.device)
        model = net[0].model
        heads = dict(
            full=Refinement.load(prior.extract.file("full"), bound["training"]["original"], gpu.device),
            narrow=fit.pu.bind(model, fit.prior_fit.file("distilled"), bound["training"]["narrow"]),
        )
        for key, value in bound["projection"].items():
            heads[key] = fit.residual.bind(model, fit.file(key), value, budget=fit.BUDGET)
        assert tuple(heads) == HEADS
        times = Counter()
        stats = blank()
        replay = Counter()
        torch.cuda.synchronize()
        start = perf_counter()
        print("restored", start - t, flush=True)
        sig = save_rows(OUTPUT, produce(net, heads, stats, times, replay, bound["panel"]))
        torch.cuda.synchronize()
        end = raw.energy(gpu.gpus)
        note = dict(bindings=bound, events=stats, predictions=sig)
        assert sum(1 for _ in ledger(note)) == size(note) and bindings(pin) == bound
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
