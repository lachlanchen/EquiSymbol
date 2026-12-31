"""Only the visual question and the collection are available to the reader."""

from collections import Counter
from zipfile import ZipFile
from time import perf_counter
import sys
import cv2
import torch
from equisymbol.document_eye import (
    history as m,
    plate_index as scan,
    subject_gate as gate,
)
from research.book_history import emit as old, directory
from . import study as s, review
from .study import c, h

FILES = s.WORK / "answers.gz"
PAGES = s.WORK / "pages.gz"
MEDIA = s.WORK / "ink.zip"


def candidates(fit, bank):
    row = fit["model"]
    return gate.RoutedFocus.restore(bank["models"], row["path"], row["state"])


def route(mask, bins):
    active = torch.where(mask)[0]
    n = len(active)
    possible = n >= 2 and int(active[-1] - active[0]) >= gate.GAP
    bucket = n // 8
    return dict(
        n=n,
        possible=possible,
        positive=bool(possible and 2 * bins[1][bucket] > bins[0][bucket]),
    )


def decision(model, strip, bins):
    x = torch.from_numpy(strip.ink)[None]
    f, img, score = model.measure(x)
    single = model.decode_one(f)
    pair = model.pair(x)
    count = route(img[0], bins)
    visual = score.item()
    selected = pair if visual > 0 else single
    assert torch.equal(selected, model(x))
    return dict(single=single[0].numpy(), pair=pair[0].numpy()), count, visual


def pick(value):
    return "pair" if value else "single"


def switch(a, b):
    return dict(
        single="single", pair="pair", visual=pick(a > 0), count=pick(b["positive"])
    )


@torch.inference_mode()
def main(pin):
    t, b = s.start(
        "emit",
        s.NET,
        s.path("fit"),
        s.R / "emit.py",
        s.R / "review.py",
        h.path("directory"),
        h.path("fit"),
        h.R / "directory.py",
        h.R / "emit.py",
        h.S / "plate_index.py",
        h.S / "history.py",
        h.V / "point_and_read.py",
        h.V / "shape_names.py",
        "equisymbol/visible_reply.py",
        "radial/stream_exchange.py",
        "radial/ilm/tokens.py",
    )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    tick = perf_counter()
    fit = s.read("fit", pin)
    panel = s.read("panel", fit["panel"])
    stock = h.read("fit", fit["bank"])
    d, index = directory.get(s.OLD["directory"])
    alphabet = scan.names.Alphabet.load(h.file(d, directory.ALPHABET))
    books = {k: h.ed.book(k) for k in h.BOOKS}
    camera = scan.camera()
    net = candidates(fit, stock)
    reader = m.Pointer(net, alphabet)
    restore = perf_counter() - tick
    packets = {}
    ledger = []
    costs = Counter()
    checks = Counter()
    verified = Counter()

    def build(output):
        with ZipFile(output, "w") as zip:
            for i, r in enumerate(c.consume(review.SOURCES, panel["requests"])):
                now = perf_counter()
                pic = m.picture(old.value(r))
                sha = m.ink.visual_hash(pic)
                assert sha == r["digest"]
                strip = m.thin_line(m.gaze.unroll(pic))
                costs.update(camera=perf_counter() - now)
                now = perf_counter()
                signals, count, value = decision(net, strip, fit["model"]["bins"])
                costs.update(switch_and_both=perf_counter() - now)
                choose = switch(value, count)
                calls = {}
                for tag, x in signals.items():
                    now = perf_counter()
                    answer = dict(
                        rgb=sha, size=list(pic.size), **m.propose(strip, alphabet, x)
                    )
                    match = index.rank(answer, None, "all")
                    costs.update({tag: perf_counter() - now})
                    winner = match["answer"]
                    addr = None
                    if winner:
                        addr = winner["edition"] + "/" + str(winner["page"])
                        if addr not in packets:
                            now = perf_counter()
                            _, page = index.issue(camera, books, answer, match)
                            costs.update(restore_page=perf_counter() - now)
                            for path, pixels in page.files.items():
                                zip.writestr(addr + "/" + path, pixels)
                            packets[addr] = {
                                k: page.record[k] for k in ("boxes", "sha256")
                            }
                    calls[tag] = dict(
                        question=answer,
                        match=match,
                        packet=addr,
                        points=c.digest(x.tobytes()),
                    )
                if r["print"] == "standard" and verified[r["panel"]] < 8:
                    for channel, query in old.channels(r["text"]):
                        assert reader.read(query) == calls[choose["visual"]]["question"]
                        checks[channel] += 1
                    verified[r["panel"]] += 1
                ledger.append(
                    dict(
                        panel=r["panel"],
                        ordinal=r["ordinal"],
                        image=sha,
                        calls=calls,
                        count=count,
                        score=value,
                        choose=choose,
                    )
                )
                if (i + 1) % 120 == 0:
                    print(i + 1, len(packets), flush=True)

    c.install(MEDIA, build)
    assert (
        len(ledger) == panel["fresh"] + panel["earlier"]
        and len(checks) == 5
        and set(checks.values()) == {16}
    )
    s.end(
        "emit",
        t,
        b,
        fit=pin,
        count=len(ledger),
        arms=list(s.ARMS),
        channels=checks,
        restore=restore,
        ledger=c.rows(FILES, ledger),
        packets=c.rows(PAGES, [dict(key=k, data=v) for k, v in packets.items()]),
        archive=c.sha(MEDIA),
        addresses=len(packets),
        seconds=dict(costs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
