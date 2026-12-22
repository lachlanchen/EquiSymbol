"""Release replay for the visual question reader at the public interface."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import resource
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from equisymbol import read_surround as cli
from equisymbol.bind_word import as_rgb
from equisymbol.visual_dialogue import reading
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_folio import png
from research.printed_address import product as first
from research.reading_field import study as gpu

from . import result, study as s
from .study import c, base
from research.printed_address import source as pages

SELECTED = "1200454/separation"

EXAMPLES = s.A / "examples"
BENCH = s.W / "time.jsonl.gz"
PREVIOUS = "b12ead5b84e98477ed68cc30bcfabe9403519b985ca8da41970d4a49ff3a5b6d"


def cost(fn):
    torch.cuda.synchronize()
    t = perf_counter_ns()
    value = fn()
    torch.cuda.synchronize()
    return value, perf_counter_ns() - t


def check(y, expected):
    return dict(
        location=y.box == expected["box"],
        pixels=c.digest(y.glyphs.payload) == expected["packet"],
        spelling=y.reading == expected["reading"],
        stop=y.stop == expected["stop"],
    )


def timing(reader, refs, items):
    times = []
    pairs = pages.pairs(refs)
    with ZipFile(pages.IMAGES) as z:
        for a, b in pairs:
            pic = pages.member(z, refs[a])
            assert refs[a]["rgb"] == refs[b]["rgb"]
            for i, j in ((a, b), (b, a)):
                opened, scene = cost(lambda: reader.open(pic))
                y, first = cost(lambda: opened.ask(refs[i]["question"]))
                x, second = cost(lambda: opened.ask(refs[j]["question"]))
                times.append(
                    dict(
                        first=i,
                        second=j,
                        open_ns=scene,
                        ask_ns=first,
                        new_ns=scene + first,
                        reuse_ns=second,
                        initial=check(y, items[i]["arms"][SELECTED]),
                        repeated=check(x, items[j]["arms"][SELECTED]),
                    )
                )
    assert len(times) == 318
    key = c.rows(BENCH, times)
    summary = {}
    for name in ("open_ns", "ask_ns", "new_ns", "reuse_ns"):
        z = np.array([t[name] for t in times])
        summary[name] = dict(
            median_ns=float(np.median(z)),
            p95_ns=float(np.percentile(z, 95)),
            total_ns=int(z.sum()),
        )
    checks = {
        k: {field: sum(x[k][field] for x in times) for field in times[0][k]}
        for k in ("initial", "repeated")
    }
    return dict(
        summary=summary,
        checks=checks,
        requests=len(times) * 2,
        photos=len(pairs),
        private=key,
    )


def original(out, page):
    info = c.read(out / "reply.json")
    for k, h in info["files"].items():
        c.check(out / k, h)
    mark = reading.opaque((out / "answer.eqg").read_bytes()).cells
    assert len(mark) == 1
    region = np.asarray(page.crop(info["box"]).convert("RGBA"))
    np.testing.assert_array_equal(mark[0].pixels(), region)
    with Image.open(out / "answer.png") as im:
        np.testing.assert_array_equal(np.asarray(im.convert("RGBA")), region)
    return info


def cold(example, path, root):
    out = root / "isolated"
    args = [
        "--page",
        str(path),
        "--text",
        example["ask"],
        "--out",
        str(out),
        "--device",
        "cuda",
    ]
    wrapper = (
        "from research.reading_field import study as g\n"
        "from equisymbol.read_surround import main\n"
        "with g.device({}): main()"
    )
    t = perf_counter_ns()
    cmd = subprocess.run(
        [sys.executable, "-c", wrapper, *args],
        check=True,
        capture_output=True,
        timeout=240,
    )
    elapsed = perf_counter_ns() - t
    info = original(out, as_rgb(path.read_bytes()))
    assert c.orjson.loads(cmd.stdout.splitlines()[-1])["box"] == info["box"]
    return dict(
        process_ns=elapsed,
        max_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        box=info["box"],
        packet=info["files"]["answer.eqg"],
        stop=info["stop"],
        spelling=info["spelling"],
    )


def public(reader, plan, paths, tmp):
    files = {}
    summary = {}
    streams = {}

    def issue(key, photo, query, *, retain=False, target=None):
        out = tmp / key
        result = reader.ask(query, page=photo, explain=True)
        info = result.save(out)
        assert original(out, as_rgb(photo)) == info
        streams[key] = result.glyphs
        record = dict(
            box=info["box"],
            packet=info["files"]["answer.eqg"],
            spelling=info["spelling"],
            stop=info["stop"],
        )
        if target is not None:
            record["correct"] = record["stop"] == "end" and c.normalize(
                record["spelling"]
            ) == c.normalize(target)
        summary[key] = record
        if retain:
            for name in ("answer.eqg", "answer.png", "reply.json"):
                p = EXAMPLES / key / name
                f = out / name
                if p.exists():
                    c.check(p, c.sha(f))
                else:
                    c.install(p, lambda fd: fd.write(f.read_bytes()))
                    p.chmod(0o644)
                files[str(p)] = c.sha(p)

    for x in plan["examples"]:
        issue(
            x["key"],
            paths[x["image"]].read_bytes(),
            x["ask"],
            retain=True,
            target=x["target"],
        )
    first = plan["examples"][0]
    q = first["ask"]
    same = paths[first["image"]].read_bytes()
    typed = reading.take(q)
    ids = vocabulary().encode(q)
    issue("tokens", same, Pieces.native(ids))
    issue("glyphs", same, reading.opaque(typed.assets()["glyphs.eqg"]))
    issue("image", same, png(typed.picture()))
    issue("again", streams[first["key"]], "What word do you see?")
    equality = {
        k: all(summary[k][key] == summary[first["key"]][key] for key in summary[k])
        for k in ("tokens", "image", "glyphs")
    }
    return summary, files, equality


def qualified(declared, checks, matched, cold):
    ok = (
        cold
        and all(matched.values())
        and all(n == 318 for record in checks.values() for n in record.values())
    )
    useful = all(declared[k] for k in ("local", "first_local", "ahead", "size"))
    return dict(replay=ok, optional=useful and ok, law=declared["law"])


def main(pin):
    from equisymbol.surround_release import SELECTOR

    t = s.start("product", True)
    ready, b = s.read("recount", pin)
    if not ready["passed"]:
        raise ValueError("Recount required")
    score, links = s.read("result", ready["result"])
    items, refs, _, p = result.access(score["seal"])
    closed, more = s.read("seal", score["seal"])
    fit, details = s.read("fit", closed["fit"])
    r = fit["fits"]["1200454"]["separation"]
    assert r["sha"] == SELECTOR and s.selector(1200454, "separation") == cli.WEIGHT
    c.check(cli.WEIGHT, SELECTOR)
    owner = base.optics.prior
    old = owner.read("product", PREVIOUS)
    plan, paths = first.acquire(old["examples"])
    b |= (
        links
        | p
        | more
        | details
        | s.bind(
            s.R / "product.py",
            s.R / "result.py",
            owner.R / "product.py",
            owner.path("product"),
            "equisymbol/bind_word.py",
            "equisymbol/read_surround.py",
            "equisymbol/surround_release.py",
            "equisymbol/glyph_search_release.py",
            "equisymbol/find_print.py",
            "surround-files.txt",
            cli.WEIGHT,
            owner.A / "examples.json",
            owner.A / "examples.md",
            *paths.values(),
        )
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    info = {}
    with TemporaryDirectory(dir=s.W) as d:
        tmp = Path(d)
        firstcase = plan["examples"][0]
        load = cold(firstcase, paths[firstcase["image"]], tmp)
        with gpu.device(info) as device:
            model, laptime = cost(lambda: cli.Reader.load(device))
            components = {
                k: sum(p.numel() for p in v.parameters())
                for k, v in (
                    ("choice", model.net),
                    ("detector", model.optics.detector),
                    ("matcher", model.optics.matcher),
                    ("scene", model.view),
                )
            }
            assert components == score["parameters"]["components"]
            samples, files, matched = public(model, plan, paths, tmp)
            times = timing(model, refs, items)
        cold_matched = all(
            samples[firstcase["key"]][k] == load[k]
            for k in ("box", "packet", "spelling", "stop")
        )
    c.verify(files)
    checks = qualified(ready["gates"], times["checks"], matched, cold_matched)
    print(checks, times, matched, flush=True)
    s.publish(
        "product",
        t,
        b,
        recount=pin,
        fit=closed["fit"],
        gpu=info,
        load_ns=laptime,
        cold=load,
        warm=times,
        model=score["parameters"],
        items=samples,
        first_example_matched=matched,
        cold_matched=cold_matched,
        files=files,
        checks=checks,
        station_letters={
            k: sum(
                x["correct"] for name, x in samples.items() if name.startswith(k + "-")
            )
            for k in ("en", "zh")
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
