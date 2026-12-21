"""Verify all four sparse and three dense views, positions and visual feedback."""

import math
import sys
from zipfile import ZipFile

import numpy as np
from equisymbol.visual_dialogue import ink, reading, prompt, reading_field as field
from equisymbol.visual_dialogue import site_estimator as policy, site_budget
from research.visual_dialogue import responses
from research.open_sheet import study as prior, emit as original
from research.reading_field import material, fetch
from . import study as s, emit
from .study import c


def archive(meta):
    stamp = meta["stamp"]
    if meta["pages"] != 500 or meta["questions"] != 2801:
        raise ValueError("Wrong input pool")
    for i, chunk in zip(range(0, 500, emit.PART), meta["parts"], strict=True):
        if chunk != emit.checked(i, stamp) or chunk["pages"] != min(500 - i, emit.PART):
            raise ValueError("Changed group of page responses")
        root = emit.location(i)
        book, images = s.FILES
        items = list(c.consume(root / book, chunk["files"][book]))
        if (
            sum(r["n"] for r in items) != chunk["questions"]
            or len(items) != chunk["pages"]
        ):
            raise ValueError("Incomplete part")
        yield chunk, items, root / images


def selection(mode, entry, image):
    shape = field.grid(image.size, policy.DENSE.get(mode, policy.LARGE))
    keep = tuple(entry["keep"])
    assert entry["mode"] == mode and entry["shape"] == list(shape)
    count = math.prod(shape)
    k = min(count, policy.BUDGET) if mode in policy.THIN else count
    assert len(keep) == k and all(
        isinstance(x, int) and not isinstance(x, bool) and 0 <= x < count for x in keep
    )
    assert list(keep) == sorted(set(keep))
    assert ("prediction" in entry) == (mode in ("response", "mass"))
    assert ("certificate" in entry) == (mode == "response")
    if mode in ("response", "mass"):
        forecast = np.asarray(entry["prediction"], dtype=np.float32)
        if (
            forecast.shape != (count + 1, 2)
            or not np.isfinite(forecast).all()
            or (forecast < 0).any()
            or not np.allclose(forecast.astype(float).sum(0), 1.0, rtol=1e-5)
        ):
            raise ValueError("Invalid recorded measures")
        if mode == "response":
            x = entry["certificate"]
            cut = site_budget.Removal(
                keep,
                int(x["numerator"]),
                int(x["denominator"]),
                None if x["gap"] is None else int(x["gap"]),
                x["steps"],
            )
            assert cut.record() == x and 1 <= cut.rounds <= 64
            site_budget.certificate(*forecast.T, cut)
        else:
            order = sorted(range(count), key=lambda j: (-float(forecast[j, 1]), j))
            assert keep == tuple(sorted(order[:k]))
    elif mode == "contrast":
        strengths = policy.details(image, shape)
        assert keep == tuple(
            sorted(sorted(range(count), key=lambda i: (-int(strengths[i]), i))[:k])
        )
    elif mode == "grid":
        assert keep == policy.raster(shape, k)
    elif mode in policy.DENSE:
        assert keep == tuple(range(count))
    else:
        raise ValueError("Unknown reader")
    return list(shape), count - k


def verify(z, known, tok, source, obs, shape, skipped):
    ids = prompt.script(
        tok, [None, field.ROLE + source["question"]], [math.prod(shape)]
    )
    first = ids.index(prompt.IMAGE_ID)
    off = first + math.prod(shape) + 1
    assert ids[off - 1] == tok.convert_tokens_to_ids("<|vision_end|>")
    assert obs["id"] == source["id"] and obs["i"] == source["index"]
    assert obs["question"] == c.digest(source["question"])
    assert obs["grid"] == shape and obs["prefix"] == len(ids) - skipped
    assert obs["reused"] == off - skipped
    assert math.isfinite(obs["seconds"]) and obs["seconds"] > 0
    assert obs["output"]["limit"] == field.CAP
    responses.replay(z, obs["output"], known)
    return off - skipped


def check_page(z, known, tok, row, questions, image, i):
    assert row["page"] == i and row["n"] == len(questions)
    assert row["order"] == list(emit.order(i)) and set(row["arms"]) == set(policy.MODES)
    assert row["rgb"] == questions[0]["rgb"] == ink.visual_hash(image)
    assert row["encoded"] == questions[0]["encoded"]
    source = row["source"]
    assert (
        source["size"] == list(image.size)
        and source["positioned"]
        and source["regions"] >= 1
    )
    if "heights" in source:
        assert min(source["heights"]) > 0 and sum(source["heights"]) == image.height
    for item in questions:
        assert item["rgb"] == row["rgb"] and item["encoded"] == row["encoded"]
        assert reading.take(item["question"]).lexical(tok) == item["question"]
    assert all(row[k] > 0 and math.isfinite(row[k]) for k in ("scan_s", "archive_s"))
    main = row["arms"]["response"]
    for mode, run in row["arms"].items():
        shape, dropped = selection(mode, run["details"], image)
        if mode == "mass":
            assert main["details"]["prediction"] == run["details"]["prediction"]
        for item, out in zip(questions, run["replies"], strict=True):
            prefix = verify(z, known, tok, item, out, shape, dropped)
            assert run["memory"] == dict(
                prefix=prefix, grid=shape, bytes=36 * 8 * 128 * 2 * 2 * prefix
            )
        for key in ("regular_s", "open_s", "close_s"):
            assert run[key] > 0 and math.isfinite(run[key])
        assert (
            run["regular_s"]
            >= run["open_s"] + sum(x["seconds"] for x in run["replies"]) - 1e-7
        )
    jobs = [(questions[-1], -1), (questions[0], 0)] if i < s.REPEAT else []
    failures = 0
    for (item, j), out in zip(jobs, row["isolation"], strict=True):
        h, w = main["details"]["shape"]
        verify(z, known, tok, item, out, [h, w], h * w - len(main["details"]["keep"]))
        failures += int(main["replies"][j]["output"] != out["output"])
    return failures


def main(answers):
    from transformers import AutoTokenizer

    stage = "verified"
    tick = s.start(stage)
    meta, files = s.load("answers", answers)
    files |= s.code("audit")
    assert original.pins().items() <= files.items()
    items, pages = prior.requests()
    images = original.originals(items)
    tok = AutoTokenizer.from_pretrained(fetch.SOURCE, local_files_only=True)
    i = errors = n = t = repeats = 0
    for chunk, rows, path in archive(meta):
        known = set()
        with ZipFile(path) as z:
            for r in rows:
                questions = pages[i]
                image = material.picture(images.pop(questions[0]["rgb"]))
                errors += check_page(z, known, tok, r, questions, image, i)
                n += len(questions)
                if i < s.TIMED:
                    t += len(questions)
                repeats += len(r["isolation"])
                i += 1
            assert len(z.namelist()) == len(known) == chunk["packets"]
            assert set(z.namelist()) == {h + ".eqg" for h in known}
        if i % 64 == 0:
            print("verified pages", i, "replies", n * len(policy.MODES), flush=True)
    assert (
        not images
        and i == 500
        and n == 2801
        and t == meta["primary"] == 398
        and repeats == 2 * s.REPEAT
    )
    assert n * len(policy.MODES) == meta["regular"] == 19607
    s.publish(
        stage,
        tick,
        files,
        answers=answers,
        pages=i,
        questions=n,
        regular=meta["regular"],
        primary=t,
        repetitions=repeats,
        isolation_errors=errors,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
