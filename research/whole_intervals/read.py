"""Measure raw inference from one picture through EQG and its readable strip.

The vision run opens only request digests and images. No source strings,
other questions, teacher labels, references or previous outcomes enter read().
"""

from collections import Counter
import gc
from time import perf_counter
import sys
import zipfile
import torch
from equisymbol.ink_span import answer
from radial.ilm.tokens import lexicon
from research.ink_span import panels, weights, read as old
from . import study as w
from .study import s, c

ARMS = w.ARMS
LEDGER = w.W / "answers.jsonl.gz"
OUTPUT = w.W / "answers.zip"
cost = old.cost


def books(point, whole):
    x, y = w.read("point", point), w.read("whole", whole)
    keys = (
        "seed",
        "sizes",
        "steps",
        "order",
        "random_final",
        "dropout_final",
        "initial",
        "dropout",
        "course",
        "ancestor",
        "learning_rate",
        "total",
    )
    assert all(x[k] == y[k] for k in keys)
    assert (
        x["state"] != y["state"]
        and x["competition_weight"] == 0
        and y["competition_weight"] == 0.25
    )
    data = w.read("course", x["course"])
    assert data["scan"] == w.OPTICS
    assert w.read("roster", data["roster"])["panels"] == w.SPLIT[0]
    assert y["sizes"] == [data["views"]] * 3
    return (
        s.load("panels", w.SPLIT[0]),
        dict(point=x, whole=y),
        s.load("scan", w.OPTICS),
    )


def restore(arm, fit, view, device):
    return answer.Model.restore(
        s.EYE, view["state"], w.W / (arm + ".safetensors"), fit[arm]["state"], device
    )


def main(point, whole):
    paths = [s.R / x for x in ("read.py", "weights.py", "panels.py", "alphabet.py")]
    paths.extend(
        s.S / x
        for x in ("answer.py", "eye.py", "camera.py", "interval.py", "context.py")
    )
    t, b = w.begin(
        "vision",
        *paths,
        s.file("panels"),
        w.path("point"),
        w.path("whole"),
        w.R / "read.py",
        s.EYE,
        "equisymbol/visible_reply.py",
        "equisymbol/visual_dialogue/reading_edition.py",
        "equisymbol/visual_dialogue/print_run.py",
        "radial/stream_exchange.py",
        "radial/stream_tape.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
        gpu=True,
    )
    data, fit, view = books(point, whole)
    pages = panels.sheets(data)
    assert len(pages) == 275
    readies = {}
    counts = {}
    outputs = []
    delivered = set()
    stamp = perf_counter()
    lexicon()
    codec_load = perf_counter() - stamp
    start = s.energy()
    with zipfile.ZipFile(
        c.check(panels.PHOTOS, data["archive"])
    ) as originals, zipfile.ZipFile(OUTPUT, "x") as archive:
        for arm in ARMS:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = s.energy()
            tick = perf_counter()
            net = restore(arm, fit, view, "cuda")
            torch.cuda.synchronize()
            load = perf_counter() - tick
            table = weights.footprint(net)
            times = {}
            counts[arm] = Counter()
            passed = 0
            for info in old.sequence(pages):
                picture = panels.photo(originals, info["source"])
                torch.cuda.synchronize()
                t0 = perf_counter()
                response = net.read(picture, hard=False)
                torch.cuda.synchronize()
                seconds = perf_counter() - t0
                a = response.record()
                for content, key in ((response.eqg, "eqg"), (response.png, "png")):
                    if content is None:
                        assert a[key] is None and a["status"] != "complete"
                    elif a[key] not in delivered:
                        archive.writestr(zipfile.ZipInfo(a[key] + "." + key), content)
                        delivered.add(a[key])
                times.setdefault(info["corpus"] + "_" + info["view"], []).append(
                    seconds
                )
                outputs.append(info | dict(arm=arm, time=seconds, reply=a))
                counts[arm][a["status"]] += 1
                passed += 1
                if passed % 250 == 0:
                    print(
                        arm,
                        "images",
                        passed,
                        "sec",
                        round(perf_counter() - tick, 2),
                        "total",
                        len(outputs),
                        flush=True,
                    )
            assert passed == 3300
            readies[arm] = dict(
                load=load,
                seconds=perf_counter() - tick,
                footprint=table,
                clock=cost(times),
                device=s.measure(begin),
            )
            del net
    assert len(outputs) == 6600
    assert all(readies[a]["footprint"]["saved"] == fit[a]["total"] for a in ARMS)
    with zipfile.ZipFile(OUTPUT) as src:
        assert len(delivered) == len(src.namelist()) and src.testzip() is None
    digest = c.rows(LEDGER, outputs)
    print("emissions", counts, "register", digest, flush=True)
    w.emit(
        "vision",
        t,
        b,
        roster=w.SPLIT[0],
        point=point,
        whole=whole,
        runs=readies,
        device=s.measure(start),
        status=counts,
        codec_load=codec_load,
        stored=len(delivered),
        n=len(outputs),
        ledger=digest,
        pictures=c.sha(OUTPUT),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
