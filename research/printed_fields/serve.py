"""Replay real application calls. No target labels or reference index needed."""

from base64 import b64decode
from collections import Counter
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile
import sys
import numpy as np
import torch

from radial.ilm.tokens import vocabulary, lexicon
from equisymbol.document_eye import (
    field_station as station,
    field_directory as d,
    pages,
    room,
)
from . import native, study as f, directory
from .study import c

PLAN = "1f4c6c2980f211095ffdb147ce24807cbe6090a8c533624efe2a8c3d74389a5f"
STAGE = "delivery"
LOG = "delivery.gz"


def load(pin):
    audit = f.get("check", pin)
    outcome = f.get("result", audit["result"])
    assert audit["checked"] and outcome["decision"] == audit["decision"]
    seal = f.get("seal", audit["seal"])
    original = f.get("native", seal["native"])
    source = f.get("sources", original["sources"])
    tasks = f.rows(source, f.INPUTS)
    results = f.rows(original, native.OUTPUTS)
    packets = c.read(f.private(original, native.FILES))
    assert len(tasks) == len(results) == 832
    return original, source, tasks, results, packets


def versions(text):
    glyphs = pages.unwrap(text, 96)
    yield "tokens", list(vocabulary().encode(text))
    yield "glyphs", glyphs
    yield "eqg", d.Carrier.make(lexicon(), glyphs).payload
    yield "picture", d.png(d.eye.question(text))


def match(call, expected, entries, archive):
    assert call["continuation"] is None
    r = call["record"]
    q = expected["source"]
    assert r["request"] == expected["request"]
    a = expected["routes"]["book"]["arms"]["agreement"]
    assert r["format"] == d.FORMAT and r["edition"] == q["edition"]
    assert r["task"] == r["mode"] == q["task"]
    for key in ("match", "reading", "entry", "status", "stop"):
        assert a[key] == r[key]
    files = {k: b64decode(blob, validate=True) for k, blob in call["files"].items()}
    assert {k: pages.sha(v) for k, v in files.items()} == r["sha256"]
    assert c.digest(files["question.png"]) == q["sha"]
    packet = a["packet"]
    if packet is None:
        assert r["output"] is r["citation"] is None and set(files) == {"question.png"}
    else:
        assert r["output"] == entries[packet]["data"]
        assert r["citation"]["rgb"] == r["raster"] == a["raster"]
        assert r["citation"]["number"] == a["entry"]["sheet"]
        assert pages.identity(pages.photo(files["original.png"])) == a["raster"]
        assert set(files) == {"question.png", "original.png", *r["output"]["files"]}
        for name in r["output"]["files"]:
            assert files[name] == archive.read(packet + "/" + name)
        ink = d.Carrier.receive(lexicon(), files["answer.eqg"])
        assert not ink.corrections and ink.ink.fingerprint == r["output"]["fingerprint"]
        assert len(ink.unidentified) == r["output"]["unassigned"]
    return c.digest(
        d.rgb_bytes(
            dict(
                request=r["request"],
                selection=r["match"],
                files=r["sha256"],
                sheet=r["citation"],
                status=r["status"],
                stop=r["stop"],
            )
        )
    )


def route(app, prompt, edition, task):
    args = dict(edition=edition, task=task)
    if station.qualified(app.fields.choice, **args):
        return app.fresh(prompt, selection=dict(edition=edition), mode=task), True
    try:
        app.fresh(prompt, selection=dict(edition=edition), mode=task)
    except ValueError as e:
        if "verified dictionary" not in str(e):
            raise
    else:
        raise AssertionError("Unqualified route was served")
    out = station.issue(
        app.fields.net,
        app.fields.editions[edition],
        prompt,
        edition,
        task,
        app.fields.release,
    )
    return app._issue(out, False, perf_counter()), False


def damage(local):
    sample = next(iter(local.editions.values()))
    book = next(iter(local.editions))
    p = station.PRIVATE / (book + ".eqfields")
    try:
        d.Directory.load(p, "0" * 64, sample.index.pdf, sample.index.state)
    except ValueError as e:
        assert "Damaged" in str(e)
    else:
        raise AssertionError("Corrupt directory admitted")
    source = next(v for v in station.books.personal() if v.original == sample.index.pdf)
    try:
        station.Volume.restore(source, sample.index, b"%PDF-changed")
    except ValueError as e:
        assert "changed" in str(e)
    else:
        raise AssertionError("Wrong volume admitted")


def times(values):
    a = np.asarray(values)
    return dict(
        n=len(values),
        median=float(np.median(a)),
        p95=float(np.quantile(a, 0.95)),
        total=float(a.sum()),
    )


def main(pin):
    t, keys = f.begin(
        STAGE,
        f.A / "serving.md",
        f.path("check"),
        f.path("result"),
        f.path("native"),
        f.path("sources"),
        f.R / "serve.py",
        f.R / "native.py",
        *directory.FILES,
        *(f.S / name for name in ("books.py", "field_station.py", "desk.py")),
    )
    # The surrounding application also serves other studies. Its exact
    # release is checked here and remains available in version control.
    host = c.pins([f.S / "room.py"])
    c.check(f.A / "serving.md", PLAN)
    torch.set_num_threads(1)
    base, source, tasks, rows, packets = load(pin)
    start = perf_counter()
    app = room.Workspace(
        SimpleNamespace(writer=None, about={}), fields=station.Desk.load(pin)
    )
    loaded = perf_counter() - start
    damage(app.fields)
    seen = set()
    out = []
    variants = []
    stats = Counter()
    with ZipFile(f.private(base, native.MEDIA)) as bank, ZipFile(
        f.private(source, f.VIEWS)
    ) as inputs:
        for q, expected in zip(tasks, rows, strict=True):
            normal = q["face"] == "normal"
            edition, task = q["edition"], q["task"]
            prompt = q["question"] if normal else native.read_image(inputs, q)
            tic = perf_counter()
            response, ready = route(app, prompt, edition, task)
            elapsed = perf_counter() - tic
            key = match(response, expected, packets, bank)
            item = response["record"]["output"]
            if item:
                stats["packets"] += 1
                stats["cells"] += item["cells"]
                stats["without_token"] += item["unassigned"]
            stats["admitted" if ready else "restricted"] += 1
            stats["requests"] += 1
            out.append(
                dict(
                    i=q["i"],
                    sha=key,
                    seconds=elapsed,
                    admitted=ready,
                    task=task,
                    edition=edition,
                    face=q["face"],
                    breakdown=response["record"]["seconds"],
                )
            )
            if normal and (edition, task) not in seen:
                seen.add((edition, task))
                for k, p in versions(prompt):
                    act, check = route(app, p, edition, task)
                    assert ready == check and key == match(act, expected, packets, bank)
                    variants.append(dict(i=q["i"], form=k, sha=key))
            if len(out) % 128 == 0:
                print(len(out), "replayed", flush=True)
    c.verify(host)
    assert len(variants) == 16 and stats["requests"] == 832
    f.publish(
        STAGE,
        t,
        keys,
        check=pin,
        registered=PLAN,
        host=host,
        seconds_to_open=loaded,
        damage_checks=2,
        counts=dict(stats),
        latency={
            k: times([r["seconds"] for r in out if k == "all" or r["task"] == k])
            for k in ("all", "entry", "date")
        },
        channels=dict(Counter(r["form"] for r in variants)),
        verified=True,
        files={
            LOG: c.rows(f.W / LOG, out),
            "forms.gz": c.rows(f.W / "forms.gz", variants),
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
