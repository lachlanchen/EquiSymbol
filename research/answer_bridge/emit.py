"""Issue the natural and supplied two-step questions. Do not open the answers."""

from collections import Counter
from copy import deepcopy
from functools import lru_cache
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import torch

from equisymbol import responsive_page as live, linked_question as join
from research.return_value import emit as controls
from research.answer_address import emit as earlier
from research.reading_quantities import emit as together
from . import population as data, study as s
from .study import c

INK = "replies.zip"
LOG = "readings.gz"
OLD = "earlier.gz"
VIEWS = ("pictured", "typed")
PROBES = ("first", "via", "exchanged", "direct")


def dependencies():
    return [
        *controls.dependencies(),
        s.R / "population.py",
        s.R / "emit.py",
        *[s.path(k) for k in (*s.FITS, "population", "course", "preflight")],
        s.E / "linked_question.py",
        s.E / "responsive_page.py",
        s.E / "paragraph_reader.py",
        "radial/stream_exchange.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
        "research/return_value/emit.py",
        "research/return_value/study.py",
        "research/reading_quantities/emit.py",
        c.check(s.PARENT, s.PIN),
    ]


def panel():
    d = controls.s.read("course", s.REHEARSAL)
    for r, p, q in controls.pairs(d):
        if r["view"] == "pictured":
            yield r, p, q
    for r, p, q in controls.retention():
        if r["view"] == "pictured" and r["corpus"] in ("en", "zh"):
            yield r, p, q


def history(readers, bank):
    engines = dict(
        retained=readers["incoming"], **{arm: readers[arm] for arm in s.FITS}
    )
    for row in together.infer(engines, panel(), bank):
        if "parts" in row:
            row["parts"]["incoming"] = row["parts"].pop("retained")
        yield row


def manifest(arm, ref):
    index = deepcopy(c.read(s.PARENT, s.PIN))
    old = index["parts"]["state"]
    weights = s.file(ref, arm + ".safetensors")
    assert (
        c.check(old, index["files"][old]["sha256"]).stat().st_size
        == weights.stat().st_size
    )
    del index["files"][old]
    index["parts"]["state"] = str(weights)
    index["files"][str(weights)] = dict(
        bytes=weights.stat().st_size, sha256=c.sha(weights)
    )
    index["fit"] = c.sha(s.path(arm))
    return index


def load(population, weights, files):
    readers = {"incoming": live.Reader.load(s.PARENT, pin=s.PIN)}
    for j, (arm, pin) in enumerate(zip(s.FITS, weights, strict=True)):
        doc = s.read(arm, pin)
        assert doc["verified"] and doc["previous"] == list(weights[:j])
        for k in doc["files"]:
            s.file(doc, k)
        assert s.read("course", doc["course"])["population"] == population
        dest = arm + ".json"
        idx = manifest(arm, doc)
        if (s.W / dest).exists():
            assert c.read(s.W / dest) == idx
            files[dest] = c.sha(s.W / dest)
        else:
            files[dest] = c.save(s.W / dest, idx)
        readers[arm] = live.Reader.load(s.W / dest, pin=files[dest])
    assert len({r.cuts for r in readers.values()}) == 1
    return readers


def requests(doc):
    assert doc["verified"] and doc["qualification"]
    index = list(s.rows(doc, data.INPUTS))
    n = len(index)
    assert n == doc["development"]["count"] == 2 * doc["counts"]["dev"]["pairs"]
    assert c.digest("".join(r["id"] for r in index)) == doc["development"]["ids"]
    for i, r in enumerate(index):
        assert (r["i"], r["pair"], r["donor"]) == (i, i // 2, i ^ 1)
        assert set(r) == {
            "i",
            "id",
            "pair",
            "donor",
            "first",
            "prompt",
            "second",
            "together",
            "whole",
            "prefix",
            "suffix",
            "images",
        }
        assert (
            r["second"] == index[i ^ 1]["second"]
            and r["together"] == r["first"] + " " + r["second"]
        )
    return index


def payload(r, file, field, view):
    if view == "typed":
        return r[field]
    code = r["images"][field]
    raw = file.read(code)
    assert c.digest(raw) == code
    return raw


def prepare(eye, p, q, opened):
    try:
        ask, _ = eye.question(q)
        page = opened(p)
        sight = page.observe(ask)
    except ValueError as error:
        return dict(error="camera", reason=str(error)), None, None
    return None, sight, eye.fields(sight)


def capture(eye, prepared, bank):
    error, view, fields = prepared
    if error:
        return dict(error)
    points, args = fields
    decision = eye.inspect(view, fields)
    event = bank.record(decision.decision, decision.conditional, decision.answer)
    n = len(view.original)
    observed = view.original.stream(0, n)
    work = view.original.stream(0, n, proposed=True)

    def save(cells):
        return bank.images.add(join.packet(cells))

    return dict(
        points=bank.mark(points),
        length=n,
        prompt_length=len(view.question),
        page=save(observed),
        proposed=save(work),
        prompt=save(view.question),
        event=event,
    )


def turn(eyes, r, p, q, bank, opened):
    shared = prepare(eyes["incoming"], p, q, opened)
    rows = {}
    replies = {}
    for k, eye in eyes.items():
        rec = capture(eye, shared, bank)
        rows[k] = rec
        if shared[0] is not None:
            replies[k] = None
        else:
            out = rec["event"]["response"]
            if out is None:
                replies[k] = None
            else:
                # The previous output's exact packet is the new input. Never feed
                # the spelling from the display record back into the network.
                raw = bank.raw[out["output"]["packet"]]
                assert c.digest(raw) == out["output"]["packet"]
                replies[k] = raw
    return rows, replies


class Recorder(earlier.Recorder):
    def __init__(self, z):
        super().__init__(z)
        self.raw = {}

    def record(self, gate, dist, answer):
        result = super().record(gate, dist, answer)
        if answer is not None:
            data = join.packet(answer.ink)
            name = c.digest(data)
            assert result["response"]["output"]["packet"] == name
            self.raw[name] = data
        return result


def chained(eyes, receiver, p, ink, bank, opened):
    result = {}
    cache = {}
    for arm, eye in eyes.items():
        raw = ink[arm]
        if raw is None:
            result[arm] = dict(error="no_bridge")
            continue
        if raw not in cache:
            try:
                x = join.insert(receiver["prefix"], raw, receiver["suffix"])
            except ValueError as exc:
                cache[raw] = (None, str(exc))
            else:
                cache[raw] = (x, prepare(eyes["incoming"], p, x.packet, opened))
        x, ready = cache[raw]
        if x is None:
            result[arm] = dict(error="insertion", reason=ready, bridge=c.digest(raw))
            continue
        a = capture(eye, ready, bank)
        a.update(
            bridge=c.digest(raw),
            interval=[x.start, x.stop],
            size=x.length,
            submitted=bank.images.add(x.packet),
        )
        result[arm] = a
    return result


def generate(doc, eyes, bank, oracle=None):
    receive = requests(doc)
    first = eyes["incoming"]
    opened = lru_cache(4)(first.open)
    start = perf_counter()
    with ZipFile(s.file(doc, data.MEDIA)) as pages:
        for view in VIEWS:
            for i in range(0, len(receive), 2):
                if not i % 16:
                    print(view, i, round(perf_counter() - start, 2), flush=True)
                group = receive[i : i + 2]

                def image(r, k):
                    return payload(r, pages, k, view)

                dest = image(group[0], "second")
                assert dest == image(group[1], "second")
                if oracle is None:
                    initial = [
                        turn(
                            eyes, r, image(r, "first"), image(r, "prompt"), bank, opened
                        )
                        for r in group
                    ]
                for j, r in enumerate(group):
                    if oracle is not None:
                        entity = oracle[r["i"]]
                        p = join.packet(join.marks(entity))
                        bank.images.add(p)
                        rows = dict(
                            oracle=chained(
                                eyes, r, dest, dict.fromkeys(eyes, p), bank, opened
                            )
                        )
                    else:
                        own, ink = initial[j]
                        rows = dict(
                            first=own,
                            via=chained(eyes, r, dest, ink, bank, opened),
                            exchanged=chained(
                                eyes, r, dest, initial[1 - j][1], bank, opened
                            ),
                            direct=turn(
                                eyes,
                                r,
                                image(r, "together"),
                                image(r, "whole"),
                                bank,
                                opened,
                            )[0],
                        )
                    yield dict(i=r["i"], id=r["id"], view=view, rows=rows)
                bank.raw.clear()
            opened.cache_clear()


def retain(root, files):
    assert all(not (s.W / f).exists() for f in files if (root / f).is_file())
    for k in files:
        if (root / k).is_file():
            os.rename(root / k, s.W / k)


@torch.inference_mode()
def main(pin, *weights):
    tick, b = s.begin("read", *dependencies())
    doc = s.read("population", pin)
    files = {}
    readers = load(pin, weights, files)
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        with ZipFile(root / INK, "x") as z:
            bank = Recorder(z)
            start = perf_counter()
            files[LOG] = c.rows(root / LOG, generate(doc, readers, bank))
            paired_seconds = perf_counter() - start
            old = earlier.Recorder(z)
            old.images = bank.images
            start = perf_counter()
            held = list(history(readers, old))
            other = perf_counter() - start
            kinds = Counter(x["corpus"] for x in held)
            assert (
                set(kinds) == {"switch", "en", "zh"}
                and kinds["switch"] == 1152
                and kinds["en"] + kinds["zh"] == 504
            )
            files[OLD] = c.rows(root / OLD, held)
        files[INK] = c.sha(root / INK)
        retain(root, files)
    s.finish(
        "read",
        tick,
        b,
        population=pin,
        weights=list(weights),
        files=files,
        stored=len(bank.images.stored),
        seconds=paired_seconds,
        retention_seconds=other,
        retention_requests=len(held),
        cuts=readers["incoming"].cuts,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
