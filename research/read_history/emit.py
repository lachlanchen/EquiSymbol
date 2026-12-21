"""Infer order from original RGB photos with a fixed heading for all comparisons."""

from collections import Counter
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys
import torch
import cv2
from equisymbol import sightline_model
from equisymbol.visual_dialogue import history_reader as h
from research.follow_ink import machine
from research.pictured_catalogue.audit import same
from research.pictured_catalogue.emit import Store
from . import study as s
from .study import c, t


def methods(prior, order):
    return dict(local=prior["reverse"], single=order["single"], cross=order["reverse"])


def replay(previous, subject, order, pages):
    if previous is not None:
        assert subject == previous["arms"]["meaning"]["name"]
        same(previous["direction"], order)
        old = next(x for x in previous["pages"] if x["name"] == subject)
        same(old, pages[int(order["reverse"])])


@torch.inference_mode()
def read(r, image, previous, book, actors, put):
    net, heading, direction, caption = actors
    before = h.m.now(net.net)
    if previous is None:
        proposal, location = heading.read(image)
        subject = proposal.name
        vote = dict(
            location=location.record(), packet=t.stream_packet(location.stream, put)
        )
    else:
        subject = previous["arms"]["meaning"]["name"]
        vote = None
    start = h.m.now(net.net)
    local = direction.read(image)
    switch = h.m.now(net.net)
    decision, usage = h.compare(net, image)
    middle = h.m.now(net.net)
    pages = [
        t.lookup(book, caption, reverse, subject, put) for reverse in [False, True]
    ]
    end = h.m.now(net.net)
    replay(previous, subject, local, pages)
    return dict(
        r,
        name=subject,
        vote=vote,
        pages=pages,
        order=decision,
        local=local,
        methods=methods(local, decision),
        clock=dict(
            usage,
            heading_s=start - before,
            local_s=switch - start,
            general_s=middle - switch,
            both_orders_s=end - middle,
        ),
    )


def perform(folder, actors, run, cases, archive, sources):
    fn = "marks.zip"
    costs = {}
    digests = {}
    with ZipFile(folder / fn, "x") as z:
        bank = Store(z)
        for name, n in s.SAMPLES.items():
            start = perf_counter()
            cost = Counter()

            def rows():
                with s.edition(name) as book:
                    for i, (r, im, old) in enumerate(
                        s.inputs(name, book, run, cases, archive, sources), 1
                    ):
                        y = read(r, im, old, book, actors, bank.put)
                        cost.update(y["clock"])
                        cost["n"] += 1
                        yield y
                        if i % 32 == 0:
                            print(name, i, round(perf_counter() - start, 1), flush=True)

            file = name + ".jsonl.gz"
            digests[file] = c.rows(folder / file, rows())
            assert cost["n"] == n
            costs[name] = dict(cost, elapsed=perf_counter() - start)
    digests[fn] = c.sha(folder / fn)
    return costs, digests, len(bank.seen)


def main(pin):
    start = s.start("emit", True)
    source, b = s.load("source", pin)
    base, run, _, cases, archive = s.preceding()
    assert base.items() <= b.items() and source["previous"] == c.sha(archive)
    assert not any(
        (s.W / k).exists()
        for k in ["previous.jsonl.gz", "commons.jsonl.gz", "marks.zip"]
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    tick = perf_counter()
    initial = machine.sample(0)
    with TemporaryDirectory(dir=s.W) as d:
        temp = s.Path(d) / "replies"
        temp.mkdir()
        with sightline_model.opened("0", arm="original") as net:
            point, caption, direction = t.app.optics(t.POINT_FIT, small=True)
            head = h.Heading(point, net.net.device)
            meta = dict(
                general=net.about,
                local=dict(
                    pointer=t.app.count(point.network),
                    gap=t.app.count(head.language.readers["meaning"][0]),
                    caption=t.app.count(caption),
                    direction=t.app.count(direction),
                ),
                gpu=str(net.net.device),
                model=torch.cuda.get_device_name(),
            )
            meta["load_s"] = h.m.now(net.net) - tick
            clocks, files, packets = perform(
                temp, (net, head, direction, caption), run, cases, archive, source
            )
            meta.update(
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
        end = machine.sample(0)
        s.prior.check(files, temp)
        for f in files:
            (temp / f).rename(s.W / f)
    s.finish(
        "emit",
        start,
        b,
        source=pin,
        network=meta,
        clocks=clocks,
        files=files,
        packets=packets,
        energy=dict(start=initial, end=end, joules=machine.consumed(initial, end)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
