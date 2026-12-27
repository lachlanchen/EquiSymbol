"""Measure fresh warm inference from one picture through EQG and its readable strip.

The vision run opens only request digests and images. No source strings,
other questions, teacher labels, references or previous outcomes enter read().
"""

from collections import Counter
import gc
from time import perf_counter
import sys
import zipfile
import numpy as np
import torch
from equisymbol.ink_span import answer
from radial.ilm.tokens import lexicon
from . import study as s, panels, weights
from .study import c

ARMS = ("predict", "direct", "hard", "ancestor")
PRIMARY = ("predict", "direct")
LEDGER = s.W / "answers.jsonl.gz"
OUTPUT = s.W / "answers.zip"
TEXT = s.W / "tokens.jsonl.gz"


def sequence(roster):
    for page in roster:
        for j, face, view in panels.views(page):
            yield dict(
                corpus=page["corpus"],
                i=page["i"],
                j=j,
                face=face,
                view=view,
                source=page["hashes"][j][face][view],
            )


def books(book, direct, predict):
    table = s.load("panels", book)
    a = s.load("direct", direct)
    b = s.load("predict", predict)
    assert all(
        a[k] == b[k]
        for k in (
            "seed",
            "sizes",
            "steps",
            "order",
            "random_final",
            "initial",
            "course",
            "total",
            "trainable",
        )
    )
    assert (
        a["auxiliary_weight"] == 0
        and b["auxiliary_weight"] == 1
        and a["state"] != b["state"]
    )
    course = s.load("course", a["course"])
    vision = s.load("scan", course["scan"])
    return table, dict(direct=a, predict=b), vision


def restore(arm, fit, view, device):
    if arm == "ancestor":
        meta = s.load("alphabet", view["alphabet"])
        visual = weights.optical(view)
        head = weights.reader(weights.get(), meta, full=True)
        return answer.Model(visual, head).requires_grad_(False).eval().to(device)
    name = "predict" if arm == "hard" else arm
    return answer.Model.restore(
        s.EYE, view["state"], s.W / (name + ".safetensors"), fit[name]["state"], device
    )


def cost(timings):
    return {
        k: dict(
            n=len(v),
            seconds=sum(v),
            median=float(np.median(v)),
            p95=float(np.quantile(v, 0.95)),
            first=v[0],
        )
        for k, v in timings.items()
    }


def main(roster, direct, predict):
    paths = [s.R / x for x in ("read.py", "weights.py", "panels.py", "alphabet.py")]
    paths.extend(
        s.S / x
        for x in ("answer.py", "eye.py", "camera.py", "interval.py", "context.py")
    )
    t, b = s.begin(
        "vision",
        *paths,
        s.file("panels"),
        s.file("direct"),
        s.file("predict"),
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
    data, fit, view = books(roster, direct, predict)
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
            for info in sequence(pages):
                if info["view"] != "normal" and arm not in PRIMARY:
                    continue
                picture = panels.photo(originals, info["source"])
                torch.cuda.synchronize()
                t0 = perf_counter()
                response = net.read(picture, hard=arm == "hard")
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
            assert passed == (3300 if arm in PRIMARY else 1100)
            readies[arm] = dict(
                load=load,
                seconds=perf_counter() - tick,
                footprint=table,
                clock=cost(times),
                device=s.measure(begin),
            )
            del net
    assert len(outputs) == 8800
    assert all(readies[a]["footprint"]["saved"] == fit[a]["total"] for a in PRIMARY)
    with zipfile.ZipFile(OUTPUT) as src:
        assert len(delivered) == len(src.namelist()) and src.testzip() is None
    digest = c.rows(LEDGER, outputs)
    print("emissions", counts, "register", digest, flush=True)
    s.publish(
        "vision",
        t,
        b,
        roster=roster,
        direct=direct,
        predict=predict,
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
