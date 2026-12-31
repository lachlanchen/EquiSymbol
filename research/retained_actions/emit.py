"""Use the unchanged physical receiver. No answer or ID enters the reader."""

from collections import Counter
from pathlib import Path
from functools import lru_cache
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import torch
from research.answer_bridge import emit as link, population as pop
from . import study as s
from .study import c, first


def requests(panel):
    assert panel["qualification"] and panel["verified"]
    rows = list(s.rows(panel, pop.INPUTS))
    assert (
        len(rows) == panel["development"]["count"] == panel["development"]["pairs"] * 2
    )
    assert c.digest("".join(x["id"] for x in rows)) == panel["development"]["ids"]
    for j, r in enumerate(rows):
        assert r["i"] == j and r["pair"] == j // 2 and r["donor"] == j ^ 1
        assert (
            r["second"] == rows[j ^ 1]["second"]
            and r["together"] == r["first"] + " " + r["second"]
        )
        assert set(r) == {
            "i",
            "pair",
            "donor",
            "id",
            "prompt",
            "first",
            "second",
            "whole",
            "together",
            "prefix",
            "suffix",
            "images",
        }
    return rows


def run(eyes, panel, bank):
    opened = lru_cache(4)(eyes["incoming"].open)
    rows = requests(panel)
    start = perf_counter()
    with ZipFile(s.file(panel, pop.MEDIA)) as pages:
        for mode in link.VIEWS:
            for i in range(0, len(rows), 2):
                if not i % 12:
                    print(mode, i, round(perf_counter() - start, 2), flush=True)
                a, b = rows[i : i + 2]

                def img(v, k):
                    return link.payload(v, pages, k, mode)

                page = img(a, "second")
                assert page == img(b, "second")
                replies = [
                    link.turn(eyes, u, img(u, "first"), img(u, "prompt"), bank, opened)
                    for u in (a, b)
                ]
                for j, r in enumerate((a, b)):
                    first_turn, raw = replies[j]
                    pair = dict(
                        first=first_turn,
                        via=link.chained(eyes, r, page, raw, bank, opened),
                        exchanged=link.chained(
                            eyes, r, page, replies[j ^ 1][1], bank, opened
                        ),
                        direct=link.turn(
                            eyes, r, img(r, "together"), img(r, "whole"), bank, opened
                        )[0],
                    )
                    yield dict(i=i + j, id=r["id"], view=mode, rows=pair)
                bank.raw.clear()
            opened.cache_clear()


def prior(eyes, bank):
    engines = {("retained" if k == "incoming" else k): v for k, v in eyes.items()}
    for row in link.together.infer(engines, link.panel(), bank):
        if "parts" in row:
            row["parts"]["incoming"] = row["parts"].pop("retained")
        yield row


@torch.inference_mode()
def main(pin):
    tick, b = s.begin(
        "read",
        *link.dependencies(),
        first.R / "emit.py",
        s.path("weights"),
        s.path("panel"),
        s.path("preserve"),
        s.R / "panel.py",
        s.R / "weights.py",
        s.R / "emit.py",
    )
    weights = s.read("weights", pin)
    fit = s.read("preserve", weights["fit"])
    panel = s.read("panel", fit["panel"])
    assert fit["verified"] and weights["verified"] and panel["qualification"]
    for doc in [fit, weights]:
        for k in doc["files"]:
            s.file(doc, k)
    eyes = {
        k: link.live.Reader.load(Path(weights["indices"][k]), pin=weights["hashes"][k])
        for k in s.ARMS
    }
    assert len({r.cuts for r in eyes.values()}) == 1
    files = {}
    with TemporaryDirectory(dir=s.W) as folder:
        root = Path(folder)
        with ZipFile(root / link.INK, "x") as z:
            bank = link.Recorder(z)
            start = perf_counter()
            files[link.LOG] = c.rows(root / link.LOG, run(eyes, panel, bank))
            seconds = perf_counter() - start
            old = link.earlier.Recorder(z)
            old.images = bank.images
            start = perf_counter()
            retention = list(prior(eyes, old))
            duration = perf_counter() - start
            assert Counter(x["corpus"] for x in retention) == dict(
                en=256, zh=248, switch=1152
            )
            files[link.OLD] = c.rows(root / link.OLD, retention)
        files[link.INK] = c.sha(root / link.INK)
        for f in files:
            assert not (s.W / f).exists()
            (root / f).rename(s.W / f)
    s.finish(
        "read",
        tick,
        b,
        panel=fit["panel"],
        weights=pin,
        files=files,
        cuts=eyes["incoming"].cuts,
        seconds=seconds,
        retention_seconds=duration,
        retention_requests=len(retention),
        stored=len(bank.images.stored),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
