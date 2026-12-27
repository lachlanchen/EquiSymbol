"""Run actual public image-to-packet calls. Reserve reference scoring for a later process."""

from contextlib import nullcontext
from dataclasses import asdict
from statistics import median
import sys
from time import perf_counter
import cv2
import torch
from equisymbol import language, named_forms, point_and_read as fast, glyph_page
from equisymbol.visual_dialogue import ink
from research.train_stream_corpus import energy
from research.named_drawings.write import HORSE
from . import study as s
from .study import c

ARMS = ("compact", "original")


def cases(plan):
    for r in plan["cases"]:
        for mode in ("standard", "serif", "erased"):
            if mode in r["files"]:
                yield r["index"], mode, r["files"][mode]


def bindings(arm):
    files = [
        s.R / "write.py",
        s.prior.R / "write.py",
        "research/train_stream_corpus.py",
        "equisymbol/named_forms.py",
        "equisymbol/language.py",
        "equisymbol/glyph_page.py",
        glyph_page.DETECTOR.relative_to(s.volume.BASE),
        "equisymbol/point_and_read.py",
        "equisymbol/quote_visually.py",
        s.S / "reading_edition.py",
        s.S / "reading.py",
        s.S / "atlas_book.py",
        s.S / "layout.py",
        s.path("fit"),
        s.path("reservation"),
    ]
    if arm == "original":
        files += [
            "equisymbol/reading_recipes.py",
            s.prior.path("fit"),
            s.prior.M / "reader.json",
            s.prior.M / "reader.safetensors",
        ]
    else:
        files += [s.M / "reader.json", s.M / "reader.safetensors"]
    return files


def call(api, model, image, tag, out):
    if model is not None:
        torch.cuda.synchronize()
    tick = perf_counter()
    reply = api.ask(image, model=model) if model is not None else api.ask(image)
    if model is not None:
        torch.cuda.synchronize()
    elapsed = perf_counter() - tick
    reply.save(out)
    r = c.read(out / "reply.json")
    for k, h in r["files"].items():
        c.check(out / k, h)
    photo = ink.photo(reply.files["question.png"])
    if isinstance(image, bytes):
        assert ink.visual_hash(photo) == ink.visual_hash(ink.photo(image))
    # Compute the control for a supplied sheet even if a reader did not open one.
    if model is not None:
        order = api.reader.recognize(photo)[0]
        if r.get("answer") is not None:
            assert r["answer"]["sequence"] == std(asdict(order))
        seq = asdict(order)
    else:
        seq = r["focus"]["order"]
    return dict(key=tag, reply=c.sha(out / "reply.json"), seconds=elapsed, sequence=seq)


def std(d):
    return dict(d, captions=list(d["captions"]))


def main(arm, pin):
    assert arm in ARMS
    gpu = arm == "original"
    t, b = s.begin(arm, *bindings(arm), gpu=gpu)
    fit = s.read("fit", pin)
    a = s.read("data", fit["data"])
    plan = s.read("reservation", a["reservation"])
    folder = s.W / arm
    folder.mkdir()
    jobs = list(cases(plan))
    assert len(jobs) == len(plan["people"]) * 16
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
    start = energy([0]) if gpu else None
    opening = perf_counter()
    with language.open_model() if gpu else nullcontext(None) as model:
        if gpu:
            assert not model.about["shelf"]
            api = named_forms.Quotes()
            backing = dict(
                weights=model.about["parameters"],
                revision=model.about["revision"],
                backbone=model.about["backbone"],
            )
            torch.cuda.synchronize()
        else:
            api = fast.Quotes(reader=s.m.Reader.load(s.M, pin=fit["package"]))
            assert not torch.cuda.is_initialized()
            alpha = api.alphabet
            backing = dict(
                weights=sum(p.numel() for p in api.reader.net.parameters()),
                detector=sum(p.numel() for p in api.camera.parameters()),
                titles=len(set(alpha.names)),
                templates=len(alpha.names),
                image_index_bytes=sum(
                    x.nbytes for x in (alpha.keys, alpha.face, alpha.shapes)
                ),
            )
        load = perf_counter() - opening
        rows = []
        tick = perf_counter()
        for idx, (n, side, h) in enumerate(jobs):
            path = s.BANK / f"{n}-{side}.png"
            src = c.check(path, h).read_bytes()
            tag = f"{n}-{side}"
            rows.append(dict(**call(api, model, src, tag, folder / tag), source=h))
            if len(rows) % 64 == 0:
                print(
                    arm,
                    len(rows),
                    len(jobs),
                    round(perf_counter() - tick, 2),
                    flush=True,
                )
        batch = perf_counter() - tick
        cold = call(api, model, HORSE, "horse", folder / "horse")
        peak = torch.cuda.max_memory_allocated() if gpu else None
        assert gpu or not torch.cuda.is_initialized()
    stop = energy([0]) if gpu else None
    ledger = c.rows(folder / "timing.jsonl.gz", rows)
    times = [x["seconds"] for x in rows]
    s.publish(
        arm,
        t,
        b,
        fit=pin,
        reservation=a["reservation"],
        model=backing,
        load=load,
        first=times[0],
        warm=median(times[1:]),
        batch_wall=batch,
        batch_inference=sum(times),
        observations=len(rows),
        ledger=ledger,
        example=cold,
        peak=peak,
        samples=[start, stop],
        joules=s.prior.money(start, stop) if gpu else None,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
