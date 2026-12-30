"""Exercise the interactive reader after the shared document evaluation has closed."""

import gc
import hashlib
import os
from pathlib import Path
import sys
from time import perf_counter

import torch

from equisymbol import field
from radial.stream_folio import Folio
from research.document_reading import enroll
from research.one_field import release, common as c, documents, paragraphs
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.stream_runtime import job
from .audit import compare, digest, export, signature, tally, unlabelled, visible

ROOT = Path("evidence/stream-v1/field-sessions")
PRIVATE = Path(".local/stream-v1/field-sessions")
RULE = "7326cbf87d4c6c8077c274ff9ccc4e99a48622d506985fb7af9a50dead1190ba"
OUT = ROOT / "result.json"
LOG = PRIVATE / "sessions.jsonl.gz"
SOURCES = (
    "research/field_sessions/run.py",
    "research/field_sessions/audit.py",
    "equisymbol/field.py",
    "radial/stream_symbols.py",
    "radial/stream_folio.py",
    "equisymbol/field_system.py",
    "equisymbol/reading_session.py",
    "equisymbol/scan_plane.py",
    "research/document_reading/witness.py",
)


def inputs(model, scans, printings):
    a, _, clock = documents.saved(scans)
    del _
    assert a["bindings"]["model"] == model
    rows, images = enroll.originals(a["bindings"]["pages"])
    selected = enroll.selected(rows)
    heads = [z for z in clock if z["sweep"] == 0]
    assert len(heads) == len(selected) == 256
    for i, (r, b) in enumerate(zip(selected, heads, strict=True)):
        assert (b["index"], b["timing"]) == (r["index"], i)
        yield (
            "scans",
            b["index"],
            r["encoded"],
            images[r["page"]],
            r["question"],
            b["reply"],
        )
    del rows, images, heads, selected, clock
    gc.collect()
    x, _, times = paragraphs.saved(printings)
    del _
    assert x["bindings"]["model"] == model
    cards, docs, pages, _ = paragraphs.originals(x["bindings"])
    del _
    slots = dict()
    for item in times:
        if item["sweep"] != 0:
            continue
        index = item["index"]
        z = cards[index]
        assert (
            z["clock"] and z["condition"] == "aligned" and z["format"] == item["format"]
        )
        view = z["format"]
        assert view != "scans"
        slots.setdefault(view, set()).add(index)
        q = docs[z["ordinal"]]["questions"][z["slot"]]
        assert hashlib.sha256(q.encode()).hexdigest() == z["question"]
        yield view, index, z["raster"], pages[z["raster"]], q, item["reply"]
    assert len(slots) == 2 and {len(v) for v in slots.values()} == {128}


def failure(err):
    return dict(
        same=False,
        printed=False,
        readable=False,
        correct_interval=False,
        error=type(err).__name__,
        reason=digest(str(err)),
    )


def materialize(directory, raw, q, marks, archive, answers):
    directory.mkdir()
    picture = directory / "page.bin"
    question = directory / "question.txt"
    picture.write_bytes(raw)
    question.write_bytes(q.encode())
    assert picture.read_bytes() == raw and question.read_bytes().decode() == q
    if marks is not None:
        fs = []
        for i, b in enumerate(marks.pages(limit=256)):
            f = directory / f"request-{i}.png"
            f.write_bytes(b)
            fs.append(f.read_bytes())
        assert Folio.join(fs).cells == marks.cells
    dest = directory / "output"
    archive.commit(dest, dict(answers=answers))
    for name, b in archive.files.items():
        assert (dest / name).read_bytes() == b
    return {
        str(f.relative_to(directory)): sha(f)
        for f in sorted(directory.rglob("*"))
        if f.is_file()
    }


def process(net, kind, index, key, image, q, control, example):
    assert hashlib.sha256(image).hexdigest() == key
    base = visible(control)
    result = dict(
        group=kind,
        index=index,
        page=key,
        question=hashlib.sha256(q.encode()).hexdigest(),
        earlier=digest(base),
    )
    result["address"] = digest(result)
    folder = field.Pages()
    marks = None
    outputs = []
    page = None
    try:
        page = net.open(image)
    except ValueError as error:
        result["input_failure"] = failure(error)
    for k in ("initial", "anonymous", "repeat"):
        if page is None:
            result[k] = result["input_failure"]
            continue
        try:
            if k == "anonymous":
                marks = unlabelled(net, page, q)
                result["query_marks"] = signature(marks)
            answer = page.ask(marks if k == "anonymous" else q)
        except ValueError as error:
            result[k] = failure(error)
            continue
        saved, obs, matching, spelled = export(page, answer, folder, k)
        outputs.append(saved)
        result[k] = compare(obs, base, matching, spelled, answer.get("probability"))
    if example:
        result["artifacts"] = materialize(
            PRIVATE / kind, image, q, marks, folder, outputs
        )
    return result


def run(model, scans, printings, seal, score):
    if not __debug__ or sha(ROOT / "protocol.md") != RULE:
        raise ValueError("Design changed")
    os.umask(0o077)
    t = perf_counter()
    c.bounds(16, True)
    if OUT.exists() or PRIVATE.exists():
        raise FileExistsError("Keep the original cases")
    PRIVATE.mkdir(parents=True)
    assert (
        sha(c.PUBLIC / "freeze.json") == seal and sha(c.PUBLIC / "result.json") == score
    )
    assert read(c.PUBLIC / "result.json")["bindings"]["freeze"] == seal
    x = read(c.PUBLIC / "freeze.json")
    assert x["model"] == model
    assert (
        scans == x["bindings"]["documents"] and printings == x["bindings"]["paragraphs"]
    )
    source = {k: sha(k) for k in SOURCES}
    package = release.verified(model)
    entry = package["models"]["aligned"]
    grouped = {}
    rows = []
    with job(0.73) as runstate:
        assert runstate.world == 1
        start = perf_counter()
        net = field.OneField.load(
            release.header("aligned"), entry["sha256"], device=runstate.device
        )
        torch.cuda.synchronize(runstate.device)
        load = perf_counter() - start
        tic = perf_counter()
        for x in inputs(model, scans, printings):
            kind = x[0]
            r = process(net, *x, kind not in grouped)
            grouped.setdefault(kind, []).append(r)
            rows.append(r)
            if len(rows) % 64 == 0:
                print(len(rows), kind, round(perf_counter() - tic, 3), flush=True)
                c.device_cost(t, 2700)
        assert len({(r["group"], r["index"]) for r in rows}) == len(rows) == 512
        assert sorted(map(len, grouped.values())) == [128, 128, 256]
        h = save_rows(LOG, rows)
        assert list(load_rows(LOG, h)) == rows
        counts = {k: tally(v) for k, v in grouped.items()}
        overall = tally(rows)
        complete = all(v["certified"] == len(rows) for v in overall.values())
        examples = {k: v[0]["artifacts"] for k, v in grouped.items()}
        assert source == {k: sha(k) for k in SOURCES}
        cost = c.device_cost(t, 2700)
        assert cost["cgroup_peak"] <= 16 << 30
    write(
        OUT,
        dict(
            rule=RULE,
            release=model,
            documents=scans,
            paragraphs=printings,
            freeze=seal,
            result=score,
            manifest=entry["sha256"],
            parameters=entry["inventory"]["parameters"],
            code=source,
            log=h,
            first_files=examples,
            all=overall,
            groups=counts,
            load=load,
            input_failures=sum("input_failure" in r for r in rows),
            preserved=complete,
            cost=cost,
        ),
    )
    print("terminal", sha(OUT), complete, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
