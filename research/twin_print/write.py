"""Fresh greedy reader for every arm. Use one source page at a time."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import perf_counter
from equisymbol.visual_dialogue import surface, reading_gain as gain
from research.parallel_pages.write import stamp
from research.ink_prediction import study as old, emit
from research.recent_reading import study as news, project as reports
from research.printed_language import study as pilot, project as articles
from research.visual_dialogue import common as c
from . import project, engine, study as s

PANELS = ("reserved", "pilot", "news")

PART = 12


def directory(arm, i):
    if arm not in {a + "/" + p for a in s.ARMS for p in PANELS} or i < 0 or i % PART:
        raise ValueError("Unknown output group")
    return s.W / "outputs" / arm / f"{i:04d}"


def issue(net, arm, delta, cache, tag):
    pieces = []
    reused = []
    start = perf_counter()
    for i in range(0, len(cache.seq), PART):
        dest = directory(arm, i)
        dest.parent.mkdir(exist_ok=True, parents=True)
        group = cache.seq[i : i + PART]
        if dest.exists():
            meta = c.read(dest / "part.json")
            emit.validate(meta, group, i, tag)
            for name, sha in meta["files"].items():
                c.check(dest / name, sha)
            reused.append(i)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                block = Path(tmp) / "writing"
                block.mkdir()
                meta = emit.write(block, net, delta, cache, group, i, tag)
                emit.validate(meta, group, i, tag)
                c.save(block / "part.json", meta)
                block.rename(dest)
        pieces.append(meta)
        print(
            arm,
            i + len(group),
            "of",
            len(cache.seq),
            round(perf_counter() - start, 3),
            flush=True,
        )
    assert sum(p["cases"] for p in pieces) == len(cache.seq)
    return dict(
        parts=pieces,
        reused=reused,
        stamp=tag,
        model_s=sum(sum(p["batch_s"]) for p in pieces),
    )


def sheets(data, pages, recent):
    yield PANELS[0], project.Pages(data, False)
    short = articles.Cache(pages)
    keep = [r for r in short.turns if r["task"] == "qa"]
    short.turns = [dict(r, row=i) for i, r in enumerate(keep)]
    short.seq = articles.schedule(short.turns)
    assert len(short.seq) == 192
    yield PANELS[1], short
    latest = reports.Cache(recent)
    assert len(latest.seq) == 384
    yield PANELS[2], latest


def sources(data, pages, recent):
    return s.read("data", data), pilot.read("data", pages), news.read("data", recent)


def main(arm, pin, pages, recent):
    if arm not in s.ARMS:
        raise ValueError(arm)
    stage = "write-" + arm
    t = s.begin(stage, True)
    fitted = s.read("fit", pin)
    assert fitted["first_verified"]
    data, pdev, latest = sources(fitted["data"], pages, recent)
    bound = fitted["bindings"] | engine.bind(
        data,
        s.R / "write.py",
        s.path("fit"),
        old.R / "emit.py",
        c.R / "responses.py",
        c.M / "ink_writer.py",
        news.R / "study.py",
        news.R / "project.py",
        pilot.path("data"),
        news.path("data"),
    )
    gpu = {}
    results = {}
    with engine.loaded(gpu, fitted["cert"]) as net:
        surface.partner()
        assert gpu["plane"] == fitted["gpu"]["plane"]
        manager = nullcontext()
        if arm in s.FITS:
            ref = fitted["updates"][arm]
            state = gain.read(engine.file(arm), digest=ref["sha"])
            assert gain.identity(state) == ref["terminal"]
            manager = gain.install(net.model, state, origin=gpu["origin"])
        with manager:
            for name, cache in sheets(data, pdev, latest):
                with cache:
                    key = arm + "/" + name
                    results[name] = issue(net, key, None, cache, stamp(key, bound))
    s.publish(
        stage,
        t,
        bound,
        arm=arm,
        gpu=gpu,
        fit=pin,
        data=fitted["data"],
        pilot=pages,
        news=recent,
        results=results,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
