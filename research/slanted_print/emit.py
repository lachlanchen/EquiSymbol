"""Produce three tilted readings, two scan readings and upright retention."""

from base64 import b64decode
from collections import Counter
from io import BytesIO
from math import tan, radians
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
from PIL import Image
from research.open_reading import reserve as r, emit as prior
from . import driver as dv, reserve as a, study as s
from .study import c, old

PROBES = "upright.jsonl.gz"
RESULTS = "readings.jsonl.gz"
PACKETS = "layers.zip"
ARMS = ("plain", "known", "auto")
NATURAL = ("plain", "auto")


def open_page(archive, tag):
    payload = archive.read(tag + ".png")
    assert c.digest(payload) == tag
    with Image.open(BytesIO(payload)) as im:
        assert im.mode == "L"
        return im.copy()


def profiles(doc, log):
    seen = set()
    with dv.session("profile") as (info, profile), ZipFile(
        old.file(doc, r.PAGES)
    ) as archive:
        log.append(info)
        for x in doc["cases"]:
            for sha in a.labels(x):
                if sha in seen:
                    continue
                seen.add(sha)
                v = profile(dv.payload(open_page(archive, sha)))
                yield dict(sha=sha, **v)


def command(ask, page, side=None):
    info = dict(page=page)
    if side is not None:
        info["question"] = side
    return ask(info)


def tilted(x, archive, arm, ask):
    def get(i):
        spec = x["inputs"][i]
        im = open_page(archive, spec["sha"])
        assert im.size == (spec["width"], spec["height"])
        oracle = (
            round(tan(radians(spec["angle"])) * (im.width - 1))
            if arm == "known"
            else None
        )
        return dv.payload(im, oracle)

    sent = None
    for i in range(2):
        reply = command(ask, None if sent else get(0), get(i + 1))
        sent = reply["p"] is not None
        yield dict(
            category="tilted", arm=arm, pid=x["pid"], lang=x["lang"], side=i, **reply
        )


def retention(panel, profiles, ask):
    first = set()
    with ZipFile(old.file(panel, r.PAGES)) as archive:
        for x in panel["cases"]:
            include = x["lang"] not in first
            first.add(x["lang"])
            passage, q0, q1 = a.labels(x)
            sent = False
            for i, question in enumerate((q0, q1)):
                change = profiles[passage]["d"] != 0 or profiles[question]["d"] != 0
                if not change and not include:
                    continue
                reply = command(
                    ask,
                    None if sent else dv.payload(open_page(archive, passage)),
                    dv.payload(open_page(archive, question)),
                )
                sent = reply["p"] is not None
                yield dict(
                    category="upright",
                    arm="auto",
                    pid=x["pid"],
                    lang=x["lang"],
                    side=i,
                    changed_coordinates=change,
                    **reply,
                )


def sequence(doc, panel, profiles, log):
    for arm in ARMS:
        with dv.session(arm) as (info, ask), ZipFile(s.file(doc, a.IMAGES)) as shots:
            clock = perf_counter()
            log.append(info)
            with_times = Counter()
            if arm == "auto":
                assert info["worker"] == doc["camera"]
                before = perf_counter()
                yield from retention(panel, profiles, ask)
                with_times["upright"] = perf_counter() - before
            before = perf_counter()
            for row in doc["cases"]:
                yield from tilted(row, shots, arm, ask)
            with_times["tilted"] = perf_counter() - before
            if arm in NATURAL:
                before = perf_counter()
                for (meta, image), expected in zip(
                    a.vendors(), doc["vendors"], strict=True
                ):
                    assert meta == expected
                    response = command(ask, dv.payload(image))
                    yield dict(
                        category="scan", arm=arm, ordinal=meta["ordinal"], **response
                    )
                with_times["scan"] = perf_counter() - before
            info["elapsed"] = perf_counter() - clock
            info["parts"] = dict(with_times)


def keep(records, output, seen, totals, t):
    for v in records:
        raw = v.pop("eqr", None)
        assert bool(raw) == (v["status"] == "chosen")
        if raw:
            packet = b64decode(raw, validate=True)
            key = v["packet"] = c.digest(packet)
            if key not in seen:
                output.writestr(ZipInfo(key + ".eqr"), packet)
                seen.add(key)
        totals[v["category"] + "_" + v["arm"] + "_" + v["status"]] += 1
        if totals.total() % 24 == 0:
            print(
                totals.total(),
                v["category"],
                v["arm"],
                round(c.cost(t)["wall_s"], 2),
                flush=True,
            )
        yield v


def main(pin):
    t, b = s.begin(
        "outputs",
        s.R / "emit.py",
        s.R / "reserve.py",
        old.R / "reserve.py",
        old.R / "emit.py",
        *dv.SOURCES,
        c.check(s.path("reservation"), pin),
        c.check(old.path("outputs"), s.OLD_OUTPUT),
    )
    doc = s.read("reservation", pin)
    panel = old.read("reservation", doc["parent"])
    prior_doc = old.read("outputs", s.OLD_OUTPUT)
    # Bind the old emissions as inputs to the later identity check, no labels.
    for label in (prior.LOG, prior.INK):
        old.file(prior_doc, label)
    logs = []
    files = {PROBES: c.rows(s.W / PROBES, profiles(panel, logs))}
    data = list(s.rows(dict(files=files), PROBES))
    index = {v["sha"]: v for v in data}
    assert len(index) == len(data)
    totals = Counter()
    seen = set()
    with ZipFile(s.W / PACKETS, "x") as out:
        records = sequence(doc, panel, index, logs)
        files[RESULTS] = c.rows(s.W / RESULTS, keep(records, out, seen, totals, t))
    files[PACKETS] = c.sha(s.W / PACKETS)
    assert info_count(totals, "scan") == 2 * len(doc["vendors"])
    assert info_count(totals, "tilted") == len(ARMS) * len(doc["cases"]) * 2
    assert 4 <= info_count(totals, "upright") <= 2 * len(panel["cases"])
    s.finish(
        "outputs",
        t,
        b,
        files=files,
        reservation=pin,
        original=s.OLD_OUTPUT,
        reader=s.EXPORTED,
        counts=dict(totals),
        profiles=len(index),
        runtime=logs,
        packets=len(seen),
        profile_ms=sum(x["ms"] for x in data),
        moved=sum(x["d"] != 0 for x in data),
        total=totals.total(),
    )


def info_count(totals, prefix):
    return sum(n for k, n in totals.items() if k.startswith(prefix + "_"))


if __name__ == "__main__":
    main(*sys.argv[1:])
