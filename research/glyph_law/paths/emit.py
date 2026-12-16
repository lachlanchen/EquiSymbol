"""Matched page batches, optical measurements and full, unedited visual replies."""

from collections import Counter
import os
from time import perf_counter
import sys

from safetensors.torch import save_file
import torch

from equisymbol import paths
from radial import stream_written_log as record
from research.glyph_law import emit as primary, inputs as src
from research.glyph_law.emit import old, external
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha

PUBLIC = src.PUBLIC / "paths"
PRIVATE = src.LOCAL / "paths"
PLAN = "eb05a1c2934fd8bb2020dcc0e072f29f4ffd712d57704710bc1805cc0c0d3fae"
TEACHER = "ed3c2ff3d74d79f7c1ca8f5e99b514ad7b0921dd761453efe66e6eb9b808369f"
TASK = "translations"
ARMS = (1, 2, 4)
FREEZE = PUBLIC / "freeze.json"
COUNTS = (
    "steps",
    "live_paths",
    "evaluated_paths",
    "draws",
    "inspected_groups",
    "possible_groups",
    "all_inspected",
    "all_possible",
)
PREFIX = ("opus_en", "opus_zh", "flores_en", "flores_zh")


def files(k):
    if k not in ARMS:
        raise ValueError("Require one of the three registered widths")
    path = "paths-" + str(k)
    return PUBLIC / (path + ".json"), PRIVATE / (path + ".jsonl.gz"), PRIVATE / (path + ".safetensors")


def authenticated(prior):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Missing enrollment")
    registry, releases = primary.check(TASK, prior)
    item = releases["shared"]
    assert len(registry[TASK]) == 2048
    assert item["release"] == TEACHER and item["model"] == primary.validated("shared", TEACHER)
    return (
        registry[TASK],
        item,
        dict(
            prior=prior,
            weights=item["model"],
            arm=TEACHER,
            plan=PLAN,
            program=sha(__file__),
            paths=sha(paths.__file__),
            enrollment=src.PANEL,
        ),
    )


def strata(i):
    return PREFIX[2 * (i // 1024) + i % 2]


def details(report):
    return {k: getattr(report, k) for k in ("cost", "normalized", *COUNTS)}


def produce(prompts, pen, k, tally, tensors, captured):
    opts = old.OPTIONS
    cache = old.CameraCache(pen.writer.camera, capacity=opts["cache_bytes"], maximum=opts["max_items"])
    seen = set()
    for start in range(0, len(prompts), opts["lookahead"]):
        questions = list(map(external.page, prompts[start : start + opts["lookahead"]]))
        matched = [None] * len(questions)
        for indices in old.batch(questions):
            pages = [questions[j].page for j in indices]
            cap = questions[indices[0]].limit
            assert cap == 192
            view = cache.observe(pages, pen.writer.device)
            labels = {strata(j + start) for j in indices}
            if labels - seen:
                i = str(len(captured))
                captured.append(
                    dict(key=i, address=[j + start for j in indices], groups=sorted(labels - seen))
                )
                seen.update(labels)
                tensors[i + "-px"] = view.pixels.to("cpu").contiguous()
                tensors[i + "-roles"] = view.roles.to("cpu").contiguous()
            outputs = paths.search(pen.writer.model, *view, paths=k, maximum=cap, width=opts["width"])
            for j, o in zip(indices, outputs, strict=True):
                assert matched[j] is None
                q = questions[j]
                ans = paths.page.Answer.render(q.page, o.emission)
                rec = record.write(q.page, ans)
                assert record.read(q.page, rec) == ans
                work = details(o)
                tally.update({field: work[field] for field in COUNTS})
                tally["winner_events"] += len(rec["trace"])
                tally["pages"] += 1
                matched[j] = dict(id=q.uid, reply=rec, work=work)
        assert all(matched)
        yield from matched
        if start % 384 == 0:
            print("batch", k, start + len(questions), round(perf_counter(), 3), flush=True)
    assert seen == set(PREFIX)


def generate(k, prior):
    started = perf_counter()
    src.bounds(16, True)
    dest, log, views = files(k)
    if any(f.exists() for f in (FREEZE, dest, log, views)):
        raise FileExistsError("Already generated")
    prompts, release, binding = authenticated(prior)
    tally = Counter()
    captured = []
    tensors = {}
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = old.energy(owner.gpus)
        pen, params = primary.restore("shared", TEACHER, owner.device)
        assert params == release["parameters"]
        torch.cuda.synchronize()
        ready = perf_counter()
        digest = save_rows(log, produce(prompts, pen, k, tally, tensors, captured))
        torch.cuda.synchronize()
        seconds = perf_counter() - ready
        assert tally["pages"] == len(prompts)
        temp = views.with_suffix(".part")
        save_file(tensors, temp)
        os.replace(temp, views)
        last = old.energy(owner.gpus)
        resources = old.resources(started)
        primary.limits(resources)
        write(
            dest,
            dict(
                binding=binding,
                k=k,
                parameters=params,
                work=dict(tally),
                batches=captured,
                views=sha(views),
                file=digest,
                seconds=seconds,
                cost=resources,
                start=first,
                end=last,
                board_joules=primary.fit.joules(first, last),
            ),
        )
        print("terminal", sha(dest), k, tally["pages"], round(seconds, 3), flush=True)


def validate(prompts, release, binding, k, pin):
    path, log, views = files(k)
    if not pin or pin != sha(path):
        raise ValueError("Require the external signature for every width")
    card = read(path)
    assert card["binding"] == binding and card["k"] == k and card["parameters"] == release["parameters"]
    assert sha(views) == card["views"]
    assert sorted(sum((x["groups"] for x in card["batches"]), [])) == sorted(PREFIX)
    primary.limits(card["cost"])
    tally = Counter()
    for x, r in zip(prompts, load_rows(log, card["file"]), strict=True):
        assert x["id"] == r["id"] and 0 <= r["work"]["normalized"] <= r["work"]["cost"]
        w = r["work"]
        n = len(r["reply"]["trace"])
        assert (
            n <= w["steps"] <= 192
            and n <= w["live_paths"] <= w["evaluated_paths"] == (w["steps"] - 1) * k + 1
        )
        assert w["inspected_groups"] <= w["possible_groups"] == 147 * w["draws"]
        assert (
            w["inspected_groups"]
            <= w["all_inspected"]
            <= w["all_possible"]
            == 147 * w["evaluated_paths"]
        )
        tally.update({field: w[field] for field in COUNTS})
        tally.update(pages=1, winner_events=n)
    assert dict(tally) == card["work"]
    return card


def snapshots(prior, signals):
    prompts, release, binding = authenticated(prior)
    cards = {
        k: validate(prompts, release, binding, k, seal) for k, seal in zip(ARMS, signals, strict=True)
    }
    assert all(cards[1]["batches"] == v["batches"] for v in cards.values())
    return prompts, release, cards


def seal(prior, *signals):
    src.bounds(8, False)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    snapshots(prior, signals)
    write(FREEZE, dict(prior=prior, outputs=list(signals)))
    print("terminal", sha(FREEZE), len(signals), flush=True)


def check(freeze):
    if not freeze or sha(FREEZE) != freeze:
        raise ValueError("Require the complete three-way release")
    doc = read(FREEZE)
    return snapshots(doc["prior"], doc["outputs"])


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        generate(int(sys.argv[1]), sys.argv[2])
