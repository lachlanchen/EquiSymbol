"""Verify the two necessary gates using one supplied picture, after free grading."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import islice
from time import perf_counter
import sys

import torch
from radial import stream_visible_steps as sampling
from radial import stream_visible_reply as pen
from research.glyph_law import emit as original, inputs as src, retained
from research.glyph_law.retention import old, novel, path
from research.glyph_law.quotation import compare, data as d, emit, retention
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write

PLAN = "7894b44b4678b4c423e4d50a872638fa8f72113f6e5d13658831265d6ac8b034"
PUBLIC = d.PUBLIC / "ceiling"
RESULT = PUBLIC / "result.json"
LEDGER = d.HOME / "ceiling.jsonl.gz"
ARMS = compare.ARMS
TASK = emit.TASK


def check(result):
    if sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Changed gate study")
    report = d.checked(compare.RESULT, result)
    assert report["registration"] == d.PLAN and report["code"] == sha(compare.__file__)
    reg, records = emit.check(report["freeze"])
    past = d.checked(retained.RESULT, report["previous"])
    joint = d.checked(retention.PUBLIC / "result.json", report["retention"])
    assert joint["prior"] == report["previous"] and joint["freeze"] == report["freeze"]
    assert joint["code"] == sha(retention.__file__) and past["code"] == sha(retained.__file__)
    digests = {**past["readbacks"], **joint["readbacks"]}
    traces = {}
    grades = {}
    for a in ARMS:
        rows = load_rows(emit.raw(TASK, a, "transfer"), records[a]["outputs"]["transfer"]["file"])
        traces[a] = {item["uid"]: item["call"] for item in rows}
        folder = retained.score.PUBLIC if a == "shared" else retention.PUBLIC
        manifest = d.checked(folder / (a + "-reading.json"), digests[a])
        assert manifest["arm"] == a
        key = {}
        for r in load_rows(path(a, "transfer-grades"), manifest["ledgers"]["transfer"]):
            uid = f'{r["rank"]}/{r["side"]}/{r["mode"]}/{int(r["blank"])}'
            assert uid not in key
            key[uid] = int(r["grades"]["writer"]["exact"])
        grades[a] = key
        assert len(key) == 2160 and set(key) == set(traces[a])
    return reg, traces, grades


def targets(source):
    queries, manifest = novel.study.requests(old.sweep.TRANSFER)
    assert sha(novel.study.KEY) == d.read(novel.study.STUDY)["key"]
    result = {}
    positions = compare._marks()
    for request, addr, key in zip(queries, manifest["cases"], d.read(novel.study.KEY), strict=True):
        track = addr["track"] + "/" + addr["language"]
        rank = key["rank"]
        assert rank == request["rank"] == addr["rank"]
        pair = novel.study.marks(source.joint, request["article"], request["digests"])
        assert pair[0] != pair[1] and all(source.joint.known(x) is None for x in pair)
        for mode in ("pictures", "exchange"):
            for side in (0, 1):
                pos = positions[rank, side]
                picture = pair[key["slot"][side] ^ int(mode == "exchange")]
                for blank in (0, 1):
                    uid = f"{rank}/{side}/{mode}/{blank}"
                    result[uid] = dict(
                        track=track,
                        page=rank,
                        blank=blank,
                        side=side,
                        mode=mode,
                        pos=pos,
                        picture=picture,
                    )
    assert len(result) == 1440
    return result


def verb(net, memory, h):
    scores = net.verbs(memory, h[:, -1:])[:, 0].float()
    scores[:, pen.LIFT] = scores[:, pen.LIFT].masked_fill(~memory.cells.any(1), -torch.inf)
    lp = scores.log_softmax(dim=-1)
    peak, choice = lp.max(1)
    if not torch.isfinite(peak).all():
        raise ArithmeticError("Invalid choice")
    return choice


def steps(writer, cache, pages, locations):
    """Same groups, source camera, cache and incremental decode as the emission.

    Ordinary questions are included for batch parity. They receive a valid
    placeholder cell in the counterfactual step and are excluded from the tally.
    """
    x, roles = cache.observe(pages, writer.device)
    net = writer.model
    memory = net.encode(x, roles)
    b = len(pages)
    h, past = net.decode(memory, sampling.fresh(b, writer.device), past=None, cache=True)
    first = verb(net, memory, h)
    positions = torch.tensor(locations, dtype=torch.long, device=writer.device)
    fillers = memory.cells.long().argmax(dim=-1)
    pos = torch.where(positions >= 0, positions, fillers)[:, None]
    assert memory.cells.gather(1, pos).all()
    stamps = (x[..., 128:].float() * 255).round().byte()
    zero = torch.zeros((b, 1, pen.AREA), dtype=torch.uint8, device=writer.device)
    committed = pen.display(stamps, zero, torch.full_like(pos, pen.LIFT), pos, pos)
    after, _ = net.decode(memory, committed, past=past, cache=True)
    second = verb(net, memory, after)
    return torch.stack((first, second), dim=1).tolist()


def measure(raw, grade, expected, answer, pos, first, after):
    """Test archived decisions before applying any labels to the ceiling."""
    if not raw or raw["page"] != expected or not raw["trace"]:
        return dict(comparable=False, success=grade, problem="no aligned trajectory")
    events = raw["trace"]
    a = events[0]
    placed = a["verb"] == pen.LIFT and a["begin"] == a["end"] == pos
    replay = a["verb"] == first and (not placed or (len(events) >= 2 and events[1]["verb"] == after))
    direct = placed and len(events) == 2 and events[1]["verb"] == pen.HALT
    exact = raw["stop"] == "eos" and raw["answer"] == answer
    return dict(
        comparable=True,
        success=grade,
        placed=int(placed),
        replay=replay,
        valid=(direct == exact == bool(grade)),
    )


def groups(writer, source, cache, reg, traces, grades):
    truth = targets(source)
    iterator = old.sweep.verify("transfer", source.cases("transfer", old.sweep.TRANSFER), reg)
    while items := list(islice(iterator, old.OPTIONS["lookahead"])):
        decisions = {}
        for indices in old.batch(items):
            batch = [items[k] for k in indices]
            assert all(q.limit == 48 for q in batch)
            positions = [truth[q.uid]["pos"] if q.uid in truth else -1 for q in batch]
            results = steps(writer, cache, [q.page for q in batch], positions)
            decisions.update(zip(indices, results, strict=True))
        for j, q in enumerate(items):
            uid = q.uid
            if uid not in truth:
                assert uid.split("/")[2] == "original"
                continue
            target = truth.pop(uid)
            mark = target.pop("picture")
            if q.page is None:
                yield dict(**target, id=uid, missing=True)
                continue
            first, after = decisions[j]
            loc = target["pos"]
            positions = q.page.positions
            singleton = [i for i, x in enumerate(positions) if x == mark] == [loc]
            fits = len(positions) <= old.OPTIONS["width"]
            identity = old.record.original(q.page)
            answer = old.plan.Folio((mark,)).fingerprint
            records = {
                a: measure(traces[a][uid], grades[a][uid], identity, answer, loc, first, after)
                for a in ARMS
            }
            yield dict(
                **target,
                id=uid,
                missing=False,
                visible=identity,
                singleton=singleton,
                fits=fits,
                first=first,
                after=after,
                records=records,
            )
    assert not truth


def summarize(entries):
    n = len(entries)
    classes = defaultdict(list)
    pages = defaultdict(list)
    counts = Counter(rows=n)
    writers = {k: Counter() for k in ARMS}
    feasible = Counter()
    for row in entries:
        counts["missing"] += int(row["missing"])
        pages[row["page"]].append(row)
        if row["missing"]:
            continue
        classes[row["visible"]].append(row)
        ok = row["first"] == pen.LIFT and row["after"] == pen.HALT
        counts["bad_position"] += int(not row["singleton"] or not row["fits"])
        counts["first_failure"] += int(row["first"] != pen.LIFT)
        counts["stop_failure"] += int(row["first"] == pen.LIFT and row["after"] != pen.HALT)
        counts["feasible"] += int(ok)
        feasible[row["page"]] += int(ok)
        for name, v in row["records"].items():
            valid = v["comparable"] and v["replay"] and v["valid"]
            counts["gate_mismatches"] += int(not valid)
            dct = writers[name]
            dct["exact"] += v["success"]
            dct["right_first"] += v.get("placed", 0)
            dct["missed_feasible"] += int(ok and not v["success"])
    assert all(len(p) == 4 for p in pages.values())
    counts["pages"] = len(pages)
    counts["all_four_feasible"] = sum(v == 4 for v in feasible.values())
    counts["groups"] = len(classes)
    cap = 0
    for group in classes.values():
        distinct = {e["pos"] for e in group}
        counts["different_answers"] += int(len(distinct) > 1)
        counts["gate_conflicts"] += int(
            len({e["first"] for e in group}) > 1
            or any(len({e["after"] for e in group if e["pos"] == pos}) > 1 for pos in distinct)
        )
        multiplicities = Counter(
            e["pos"] for e in group if e["first"] == pen.LIFT and e["after"] == pen.HALT
        )
        cap += max(multiplicities.values(), default=0)
    verified = not any(
        counts[k] for k in ("missing", "bad_position", "gate_mismatches", "gate_conflicts")
    )
    if verified:
        assert max(a["exact"] for a in writers.values()) <= cap <= counts["feasible"] <= n
        assert all(a["exact"] + a["missed_feasible"] == counts["feasible"] for a in writers.values())
    return dict(
        verified=verified,
        ceiling=cap if verified else None,
        counts=dict(counts),
        writers={k: dict(v) for k, v in writers.items()},
    )


def diagnose(pin):
    start = perf_counter()
    src.bounds(16, True)
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    roster, traces, grades = check(pin)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        energy = old.energy(owner.gpus)
        model, params = original.restore("shared", d.PARENT, owner.device)
        source = old.plan.Sources()
        cache = old.CameraCache(
            model.writer.camera, capacity=old.OPTIONS["cache_bytes"], maximum=old.OPTIONS["max_items"]
        )
        rows = list(groups(model.writer, source, cache, roster, traces, grades))
        assert len(rows) == len({row["id"] for row in rows}) == 1440
        digest = save_rows(LEDGER, rows)
        bins = defaultdict(list)
        for r in rows:
            bins[r["track"] + ("/blank" if r["blank"] else "/intact")].append(r)
        assert len(bins) == 6
        stats = {k: summarize(v) for k, v in bins.items()}
        for value in stats.values():
            value["verified"] = bool(value["verified"] and d.read(compare.RESULT)["invariant"])
            if not value["verified"]:
                value["ceiling"] = None
        torch.cuda.synchronize()
        last = old.energy(owner.gpus)
        usage = old.resources(start)
        original.limits(usage)
        assert usage["wall_seconds"] < 1800
        write(
            RESULT,
            dict(
                registration=PLAN,
                code=sha(__file__),
                comparison=pin,
                parent=d.PARENT,
                ledger=digest,
                parameters=params,
                statistics=stats,
                cost=usage,
                start=energy,
                end=last,
                board_joules=emit.base.joules(energy, last),
            ),
        )
        print("terminal", sha(RESULT), {k: x["ceiling"] for k, x in stats.items()}, flush=True)


if __name__ == "__main__":
    diagnose(*sys.argv[1:])
