"""Authenticated originals, commands and glyph-level decisions."""

from pathlib import Path
import os
import json
from subprocess import check_output
from time import perf_counter

from research.visual_desk.browser import information
from research.visual_desk.nhc import PUBLIC, checked, sha, dump
from research.visual_desk import nhc_read as original
from equisymbol.day import workbook
from equisymbol.paired_stream import PairedStrip, parts
from equisymbol.glyphs import Reader

OUT = PUBLIC.parent / "paired-stream"
WORK = original.ROOT.parents[1] / "paired-stream"
PLAN = "c91dc76ff789fc832c52f7e0d82d8847a3f6cb7d696566e2873691b765f76088"
RELEASE = "377d055f60bc60790c42ee4b2752bf4a05b41dfd"
APPS = "67226a36ea4958716266a9d02d678ee3993cd6fb6bbe766c1d1fd93c4f6a4ec8"
MARKS = "f227f3d45fc960b7be99a56a7862276f241f34d40d0edf175f8752cff63aed83"
DESK = "48af4c5e558a25ae73cfdcd1b8216345fd3253287c415df67af2d3122bf3b1fe"
PARENT = "equisymbol/day/workbook.py"
WRAPPER = "equisymbol/day/static/lens.js"
NEW = "equisymbol/paired_stream.py"
MAIN = "equisymbol/glyphs.py"
INDEX = WORK / "records.json"


def local(p):
    p = Path(p)
    return str(p.relative_to(Path.cwd()) if p.is_absolute() else p)


def resources():
    s = information(os.getpid())
    assert 0 < s["memory.max"] <= 10 << 30 and len(os.sched_getaffinity(0)) == 1
    return s


def cpu():
    import torch

    os.umask(0o077)
    assert (
        __debug__
        and os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
        and not torch.cuda.is_available()
    )
    torch.set_num_threads(1)
    return resources()


def prior(name):
    return sha(check_output(["git", "show", RELEASE + ":" + name]))


def bindings():
    checked(OUT / "protocol.md", PLAN)
    report = json.loads(checked(PUBLIC / "applications.json", APPS))
    assert report["panel"] == original.PANEL and report["attempts"] == 104
    assert workbook.READERS["printed"]["pin"] == report["model"]
    old = {local(p): v for p, v in report["inputs"].items()}
    old[WRAPPER] = "4019a9391f6d86062b55dc74d641d47a01577c2854b1d44051b148224ca5d8d3"
    assert all(prior(p) == v for p, v in old.items())
    files = set(old) | {
        NEW,
        "equisymbol/stream_camera.py",
        "equisymbol/day/workbook_models.py",
        "equisymbol/visible_reply.py",
        "equisymbol/visual_dialogue/print_run.py",
        "research/paired_stream/base.py",
        "research/paired_stream/replay.py",
        "research/paired_stream/check.py",
        "research/visual_desk/nhc_score.py",
        str(OUT / "protocol.md"),
    }
    actual = {p: sha(Path(p)) for p in sorted(files)}
    assert {p for p in old if actual[p] != old[p]} == {PARENT, WRAPPER}
    return dict(
        programs=actual,
        prior=RELEASE,
        original_inputs=old,
        applications=APPS,
        reader=report["model"],
    )


def verify(binding):
    assert binding == bindings()


def roster():
    report = json.loads(checked(PUBLIC / "applications.json", APPS))
    calls = json.loads(checked(original.RUN / "calls.json", report["calls"]))
    assert len(calls) == 104
    selected = []
    for row, (req, page, question) in zip(calls, original.calls(), strict=True):
        assert all(req[k] == row[k] for k in req)
        if not row["folder"]:
            assert row["error"] and row["view"] != "both"
            continue
        directory = original.RUN / row["folder"]
        assert directory.name == row["view"] + "-" + row["id"]
        meta = json.loads(checked(directory / "record.json", row["packet"]))
        assert all(sha(directory / f) == h for f, h in meta["files"].items())
        assert (
            meta["native"]
            and meta["release"] == report["model"]
            and not meta["used_previous"]
        )
        if row["view"] == "both":
            data = checked(original.ROOT / (str(req["source"]) + ".png"), req["page"])
            assert page.raster()[0] == data and sha(question) == req["query"]
            assert meta["input"] == meta["question_input"] == "image"
            selected.append((row, meta, data, question))
    assert len(selected) == 26 and len({i[0]["id"] for i in selected}) == 26
    assert [x[0]["source"] for x in selected] == [i // 2 + 1 for i in range(26)]
    return selected


def restore():
    t = perf_counter()
    reader = Reader("printed")
    reader._desk.load("printed")
    return reader, perf_counter() - t


def canonical(d):
    return sha(
        json.dumps(
            d,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def choice(meta):
    s = meta["strips"]
    a = s["answer"]
    return dict(
        action=meta["action"],
        stop=meta.get("stop"),
        used_previous=meta["used_previous"],
        release=meta["release"],
        mass=meta["mass"],
        locations=meta["locations"],
        windows=meta["windows"],
        answer=a["packet"],
        image=a["png"],
        framed=a.get("framed"),
        quote=s.get("original", a)["packet"] if meta["action"] == "quote" else None,
    )


def state(meta):
    s = meta["strips"]
    return dict(
        page=s["page"]["packet"],
        reading=s.get("view", s["page"])["packet"],
        capture=s.get("capture", s["question"])["packet"],
        query=s["question"]["packet"],
        changed=canonical(meta["changed"]),
        choice=choice(meta),
    )


def packets(reader, page, questions, out):
    """No question, answer or source text goes into the file for a page."""
    import torch

    t = perf_counter()
    with torch.inference_mode():
        pairs = [
            PairedStrip.from_observation(reader._desk.engine.read(image)).eqr
            for image in (page, *questions)
        ]
    secs = perf_counter() - t
    info = []
    for tag, packet in zip(
        ("page", "first", "second", "third", "fourth")[: len(pairs)], pairs, strict=True
    ):
        path = out / (tag + ".eqr")
        with path.open("xb") as f:
            f.write(packet)
        reloaded = PairedStrip.loads(path.read_bytes())
        assert reloaded.eqr == packet
        info.append(
            dict(
                file=path.name,
                sha=sha(path),
                bytes=len(packet),
                marks=len(reloaded),
                raw=sha(parts(packet)[0]),
                reading=sha(parts(packet)[1]),
            )
        )
    return info, secs


def ask(reader, inputs):
    t = perf_counter()
    try:
        reply = reader.ask(*inputs)
    except (ValueError, OSError, ArithmeticError) as err:
        return None, dict(seconds=perf_counter() - t, failed=type(err).__name__)
    elapsed = perf_counter() - t
    return reply, dict(
        seconds=elapsed, failed=None, digest=canonical(state(reply.record))
    )


def size():
    n = sum(
        p.stat().st_size for root in (WORK, OUT) for p in root.rglob("*") if p.is_file()
    )
    assert n < 2 << 30
    return n


def close(name, result):
    result.update(total_bytes=size(), terminal=resources())
    print(name, dump(OUT / (name + ".json"), result), flush=True)
