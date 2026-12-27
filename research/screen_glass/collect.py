"""Sole evaluated inputs are whole bitmaps. No titles, answers or font metadata."""

from collections import defaultdict, Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

import numpy as np
import torch
from equisymbol.ink_span.answer import Model
from equisymbol.visual_dialogue.ink import visual_hash
from . import study as g, panels, glass
from .study import c, s

ARMS = ("basic", "adapted", "plane")


def jobs(arm, indices):
    for x in indices:
        for view in g.VIEWS:
            for mode in (
                ["source"]
                if view == "reference" or arm == "plane"
                else ["source", "erased"]
            ):
                yield dict(
                    i=x["i"],
                    j=x["j"],
                    view=view,
                    mode=mode,
                    source=x["views"][view][mode],
                )


@contextmanager
def engine(arm, pins):
    if arm == "plane":
        from equisymbol import language, passage

        torch.set_float32_matmul_precision("highest")
        with language.open_model() as owner:
            assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)

            def run(im, view):
                r = passage.read(owner, im, spacing=view == "reference", arm="plane")
                assert r.report["writer"] == "plane" and r.report[
                    "sheet"
                ] == visual_hash(im)
                return (
                    dict(
                        status=r.stop,
                        valid=r.report["valid"],
                        defined=r.report["text"] is not None,
                        text=r.text,
                        unknown=len(r.packet.unidentified),
                        steps=len(r.report["feedback"]),
                        positions=r.report["positions"],
                        places=r.report["boxes"],
                    ),
                    r.eqg,
                    r.png,
                )

            yield run
    else:
        choice = g.EYE if arm == "adapted" else s.EYE
        model = Model.restore(
            choice, pins[arm], s.W / "predict.safetensors", pins["context"], "cuda"
        )

        def run(im, view):
            a = model.read(im, auto=view != "reference")
            return a.record(), a.eqg, a.png

        yield run


def store(z, items, blob, ending):
    if blob is None:
        return None
    key = c.digest(blob)
    name = key + "." + ending
    if name not in items:
        items.add(name)
        z.writestr(ZipInfo(name), blob)
    return key


def main(arm, panel, trained, predicted):
    assert arm in ARMS
    paths = [
        s.S / (k + ".py") for k in ("camera", "interval", "context", "eye", "answer")
    ]
    if arm == "plane":
        menu = Path("ilm-passage-files.txt")
        paths += [
            menu,
            *(Path(k[1:]) for k in menu.read_text().splitlines() if k.startswith("/")),
        ]
    from research.ink_span import lease
    admission = lease.glass if arm == "plane" else g.begin
    t, b = admission(
        arm,
        g.R / "collect.py",
        g.R / "glass.py",
        g.R / "panels.py",
        s.file("predict"),
        g.receipt("fit"),
        g.receipt("panels"),
        s.EYE,
        g.EYE,
        *paths,
        gpu=True,
    )
    data = g.read("panels", panel)
    fit = g.read("fit", trained)
    learn = s.load("predict", predicted)
    cache = s.load("course", learn["course"])
    assert cache["scan"] == fit["scan"]
    pins = dict(basic=fit["previous"], adapted=fit["state"], context=learn["state"])
    indices = list(c.consume(panels.ROOT / "index.gz", data["files"]["index.gz"]))
    events = list(jobs(arm, indices))
    assert len(events) == (3 if arm == "plane" else 5) * data["questions"]
    root = g.W / arm
    root.mkdir(mode=0o700, exist_ok=False)
    outputs = []
    items = set()
    times = defaultdict(list)
    status = Counter()
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", data["files"]["photos.zip"])
    ) as images, ZipFile(root / "outputs.zip", "x") as archive:
        before = s.energy()
        tick = perf_counter()
        with engine(arm, pins) as call:
            torch.cuda.synchronize()
            load = perf_counter() - tick
            for n, event in enumerate(events):
                h = event["source"]
                raw = images.read(h + ".png")
                assert c.digest(raw) == h
                image = glass.read(raw)
                torch.cuda.synchronize()
                when = perf_counter()
                try:
                    info, eqg, png = call(image, event["view"])
                except (ValueError, OverflowError) as ex:
                    info = dict(status="delivery", error=str(ex))
                    eqg = png = None
                torch.cuda.synchronize()
                seconds = perf_counter() - when
                times[event["view"] + "_" + event["mode"]].append(seconds)
                status[info["status"]] += 1
                out = dict(
                    eqg=store(archive, items, eqg, "eqg"),
                    png=store(archive, items, png, "png"),
                )
                outputs.append(dict(**event, seconds=seconds, response=info, **out))
                if (n + 1) % 64 == 0:
                    print(
                        arm,
                        n + 1,
                        len(events),
                        status,
                        round(perf_counter() - tick, 2),
                        flush=True,
                    )
        gpu = s.measure(before)
    fields = {
        "outputs.zip": c.sha(root / "outputs.zip"),
        "cases.gz": c.rows(root / "cases.gz", outputs),
    }
    assert sum(1 for _ in c.consume(root / "cases.gz", fields["cases.gz"])) == len(
        events
    )
    costs = {
        k: dict(
            n=len(v),
            seconds=sum(v),
            median=float(np.median(v)),
            p95=float(np.quantile(v, 0.95)),
        )
        for k, v in times.items()
    }
    print("collected", arm, "status", status, "load", load, flush=True)
    g.publish(
        arm,
        t,
        b,
        panel=panel,
        trained=trained,
        predicted=predicted,
        weights=pins,
        load_s=load,
        counts=status,
        clock=costs,
        n=len(events),
        files=fields,
        assets=len(items),
        device=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
