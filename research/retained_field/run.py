"""Reproduce sessions and separate optical geometry from response computation."""

from __future__ import annotations
from contextlib import redirect_stdout
import gc
import io
from pathlib import Path
import os
import sys
from time import perf_counter
import torch

from equisymbol import retained_field as holding
from equisymbol.field_system import Open, OneField
from equisymbol.uncertain_page import image
from radial.stream_folio import Folio
from research.field_sessions import run as old
from research.field_sessions.audit import KEYS, digest, signature, visible, tally
from research.one_field import common as c, release
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.stream_runtime import job


ROOT = Path("evidence/stream-v1/retained-field")
PRIVATE = Path(".local/stream-v1/retained-field")
RULE = "68231db653815453f4ceb151736f8a67dae9176ba2a566475e0f42678b8e9b34"
RESULT = ROOT / "result.json"
TABLE = PRIVATE / "replies.jsonl.gz"
SOURCES = (
    *old.SOURCES,
    "research/retained_field/run.py",
    "equisymbol/retained_field.py",
    "equisymbol/uncertain_page.py",
    "equisymbol/alphabet_attention.py",
    "equisymbol/page_flow.py",
    "equisymbol/flow_planes.cpp",
    "equisymbol/flow_runs.cpp",
    "equisymbol/visual_runs.cpp",
    "equisymbol/visual_moments.py",
    "equisymbol/open_page.py",
    "equisymbol/evidence.py",
)


def restored(rec, kind):
    """Validate another path against the same visible criterion."""
    row = {k: rec.get(k) for k in KEYS}
    row["camera"] = kind
    if rec["status"] == "ok":
        for stream in ("original", "visual"):
            row[stream] = signature(rec[stream])
    return digest(visible(row))


def table(page):
    f = page.native.field
    return digest(f.region(0, len(page)))


@torch.inference_mode()
def diagnose(net, source, q):
    current = net.open(source)
    info = dict(
        camera=current.camera,
        replay=restored(net.read(q, source), current.camera),
        retained=restored(current.ask(q), current.camera),
    )
    if current.camera != "lines":
        return info
    previous = OneField.open(net, source)
    assert previous.camera == current.camera
    raw = image(source)
    direct = holding._detected(net.lines, raw, None, net.lines._centers(raw))
    intermediate = Open(net, current.camera, current.logit, direct)
    assert table(intermediate) == table(previous)
    return dict(
        **info,
        old_table=table(previous),
        new_table=table(current),
        activation_bytes=current.native.activation_bytes,
        previous=restored(previous.ask(q), previous.camera),
        intermediate=restored(intermediate.ask(q), intermediate.camera),
    )


def characterize(rows):
    a = [r for r in rows if r.get("diagnostic", {}).get("camera") == "lines"]

    def check(r, key):
        return r["diagnostic"][key] == r["earlier"]

    broken = [r for r in a if not r["former"] == r["earlier"]]
    mem = [r["diagnostic"]["activation_bytes"] for r in a]

    def status(r):
        d = r["diagnostic"]
        return dict(
            row=r["address"],
            same_table=d["old_table"] == d["new_table"],
            legacy=d["previous"] == r["former"],
            matches={
                k: check(r, k)
                for k in ("previous", "intermediate", "retained", "replay")
            },
        )

    return dict(
        requests=len(a),
        in_other_camera=sum("diagnostic" in r for r in rows) - len(a),
        first_changes=[status(r) for r in broken],
        previous_reproduced=sum(r["diagnostic"]["previous"] == r["former"] for r in a),
        same_table=sum(
            r["diagnostic"]["old_table"] == r["diagnostic"]["new_table"] for r in a
        ),
        matches={
            k: sum(check(r, k) for r in a)
            for k in ("previous", "intermediate", "retained", "replay")
        },
        max_activation_bytes=max(mem, default=0),
        total_activation_bytes=sum(mem),
    )


def command(kind, entry, row):
    directory = PRIVATE / kind
    dest = directory / "application"
    assert all(sha(directory / k) == h for k, h in row["artifacts"].items())
    command = [
        "read",
        "--device",
        "cuda",
        "--manifest",
        str(release.header("aligned")),
        "--sha256",
        entry["sha256"],
        "--output",
        str(dest),
        "--codes",
        "--source-image",
        str(directory / "page.bin"),
        "--question=" + (directory / "question.txt").read_text(encoding="utf8"),
    ]
    start = perf_counter()
    with redirect_stdout(io.StringIO()):
        holding.main(command)
    seconds = perf_counter() - start
    report = read(dest / "result.json")
    assert report["model"] == entry["sha256"] and len(report["answers"]) == 1
    assert all(sha(dest / k) == h for k, h in report["files"].items())
    response = report["answers"][0]
    obs = {k: response.get(k) for k in KEYS}
    obs["camera"] = report["camera"]
    if response["status"] == "ok":
        for key, stream in (("source", "original"), ("answer", "visual")):
            obs[stream] = signature(
                Folio.join((dest / f).read_bytes() for f in response[key]["frames"])
            )
        for k in ("text", "holes"):
            obs["unknown" if k == "holes" else k] = response["spelling"][k]
    return dict(
        seconds=seconds,
        header=sha(dest / "result.json"),
        files=len(report["files"]),
        address=row["address"],
        matches=digest(visible(obs)) == row["earlier"],
    )


def run(model, scans, printings, seal, score, first):
    if not __debug__ or sha(ROOT / "protocol.md") != RULE:
        raise ValueError("Design changed")
    os.umask(0o077)
    t = perf_counter()
    c.bounds(16, True)
    if RESULT.exists() or PRIVATE.exists():
        raise FileExistsError("Keep original answers")
    assert (
        sha(old.OUT) == first
        and sha(c.PUBLIC / "freeze.json") == seal
        and sha(c.PUBLIC / "result.json") == score
    )
    pin = read(old.OUT)
    assert (
        pin["release"],
        pin["documents"],
        pin["paragraphs"],
        pin["freeze"],
        pin["result"],
    ) == (model, scans, printings, seal, score)
    assert read(c.PUBLIC / "result.json")["bindings"]["freeze"] == seal
    assert all(sha(k) == v for k, v in pin["code"].items())
    originals = list(load_rows(old.LOG, pin["log"]))
    source = {k: sha(k) for k in SOURCES}
    entry = release.verified(model)["models"]["aligned"]
    assert pin["manifest"] == entry["sha256"] and len(originals) == 512
    PRIVATE.mkdir(parents=True)
    grouped = {}
    rows = []
    with job(0.73) as state:
        assert state.world == 1
        start = perf_counter()
        net = holding.RetainedField.load(
            release.header("aligned"),
            entry["sha256"],
            device=state.device,
            capture=True,
        )
        torch.cuda.synchronize(state.device)
        load = perf_counter() - start
        folder = old.PRIVATE
        try:
            # Only the destination of the three example directories changes.
            old.PRIVATE = PRIVATE
            for x, former in zip(
                old.inputs(model, scans, printings), originals, strict=True
            ):
                kind = x[0]
                r = old.process(net, *x, kind not in grouped)
                assert (
                    r["address"] == former["address"]
                    and r["earlier"] == former["earlier"]
                )
                r["former"] = former["initial"]["digest"]
                if kind != "scans":
                    r["diagnostic"] = diagnose(net, x[3], x[4])
                grouped.setdefault(kind, []).append(r)
                rows.append(r)
                if len(rows) % 64 == 0:
                    print(len(rows), kind, round(perf_counter() - t, 2), flush=True)
                    c.device_cost(t, 2700)
        finally:
            old.PRIVATE = folder
        assert len({r["address"] for r in rows}) == len(rows) == 512
        assert sorted(map(len, grouped.values())) == [128, 128, 256]
        h = save_rows(TABLE, rows)
        assert list(load_rows(TABLE, h)) == rows
        counts = {k: tally(v) for k, v in grouped.items()}
        overall = tally(rows)
        del net
        gc.collect()
        torch.cuda.empty_cache()
        apps = {k: command(k, entry, v[0]) for k, v in grouped.items()}
        complete = all(v["certified"] == len(rows) for v in overall.values()) and all(
            v["matches"] for v in apps.values()
        )
        diagnostic = characterize(rows)
        assert source == {k: sha(k) for k in SOURCES}
        cost = c.device_cost(t, 2700)
        assert cost["cgroup_peak"] <= 16 << 30
    write(
        RESULT,
        dict(
            rule=RULE,
            release=model,
            documents=scans,
            paragraphs=printings,
            freeze=seal,
            result=score,
            previous=first,
            manifest=entry["sha256"],
            parameters=entry["inventory"]["parameters"],
            code=source,
            log=h,
            commands=apps,
            all=overall,
            groups=counts,
            load=load,
            diagnostic=diagnostic,
            input_failures=sum("input_failure" in r for r in rows),
            preserved=complete,
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), complete, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
