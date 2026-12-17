"""Replay the answers of the selected reader from one question-blind observation per page."""

from __future__ import annotations
from collections import Counter
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol.illustrated_pages import Surface
from research.visual_roles import emit as e, grade as g, course as c, mixed as m, release as r
from research.inline_reading import emit as old
from research.glyph_law.inputs import bounds
from research.stream_runtime import job
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import write, sha
from research.emit_stream_inline import receipt
from research.question_change import paths as d
from research.one_field.common import device_cost

PUBLIC = Path("evidence/stream-v1/illustrated-pages/")
HOME = Path(".local/stream-v1/illustrated-pages/")
RULE = "c82c17ad3233d9b484c6a40ea65a4d3ffffd61bbed54a67d381e1313e8e3591d"
PANELS = ("mixed", "ordinary")


def bind(pin):
    d.check(PUBLIC / "protocol.md", RULE)
    record = d.read(g.OUT, pin)
    d.check(g.TABLE, record["ledger"])
    freeze = e.verify(record["freeze"])
    rel = d.read(r.OUT, freeze["bindings"]["release"])
    arm = record["decision"]["choice"] or "base"
    assert (
        arm in r.ARMS
        and g.decision(record["mixed"], record["ordinary"], rel["sizes"]) == record["decision"]
    )
    manifest = rel["sizes"][arm]["manifest"]
    d.check(r.header(arm), manifest)
    b = dict(
        protocol=RULE,
        result=pin,
        freeze=record["freeze"],
        release=freeze["bindings"]["release"],
        selected=record["decision"]["choice"],
        arm=arm,
        manifest=manifest,
        code={
            p: sha(p)
            for p in (
                "research/illustrated_pages/replay.py",
                "equisymbol/illustrated_pages.py",
                "equisymbol/phrases.py",
                "equisymbol/point_page.py",
                "equisymbol/open_page.py",
                "equisymbol/reading_session.py",
                "equisymbol/drawing_stream.py",
                "equisymbol/illustrated_reader.py",
                "equisymbol/visual_roles.py",
                "equisymbol/phrase_system.py",
                "equisymbol/page_flow.py",
                "research/inline_reading/emit.py",
                "research/visual_roles/emit.py",
                "research/visual_roles/grade.py",
            )
        },
    )
    return b, freeze, rel


def digest(picture):
    return old.s.h(old.serialize(picture))


def discrepancy(a, b):
    """Compare every key, including endpoints and stopping failures."""
    wrong = Counter()
    gaps = []

    def visit(left, right, k):
        if type(left) != type(right):
            wrong[k] += 1
        elif isinstance(left, list):
            if len(left) != len(right):
                wrong[k] += 1
            else:
                for v, w in zip(left, right, strict=True):
                    visit(v, w, k)
        elif isinstance(left, dict):
            if left.keys() != right.keys():
                wrong[k] += 1
            for name in left.keys() & right.keys():
                visit(left[name], right[name], name)
        elif k == "probability" and isinstance(left, float):
            if not np.isfinite([left, right]).all():
                raise ArithmeticError("Invalid answer probability")
            gaps.append(abs(left - right))
        elif left != right:
            wrong[k] += 1

    visit(a, b, "root")
    diff = max(gaps, default=0.0)
    return dict(fields=dict(sorted(wrong.items())), error=diff, matched=not wrong and diff <= 1e-5)


def sync(cuda):
    if cuda:
        torch.cuda.synchronize()


def capture(surface, raw, prompts, cuda):
    """Time raw page to original and proposed replies. Erasure and hashes are outside."""
    sync(cuda)
    start = perf_counter()
    page = None
    queue = []
    camera = None
    try:
        page = surface.open(raw)
    except (ArithmeticError, ValueError) as err:
        failure = "camera/" + type(err).__name__
    else:
        f = page.native.field.base
        camera = dict(boxes=f.boxes.tolist(), choices=f.choices.tolist())
    sync(cuda)
    opened = perf_counter()

    def answer(obs, erase):
        try:
            return obs.answer(surface.attention, erase=erase)
        except (ValueError, ArithmeticError) as err:
            return dict(failure="read/" + type(err).__name__)

    for prompt in prompts:
        if page is None:
            queue.append((failure, None, None))
            continue
        try:
            obs = page.observe(prompt)
        except (ArithmeticError, ValueError) as err:
            queue.append(("camera/" + type(err).__name__, None, None))
            continue
        if obs.head is None:
            queue.append(("width", None, None))
        else:
            queue.append((None, obs, answer(obs, False)))
    sync(cuda)
    finish = perf_counter()
    rows = []
    samples = []
    for text, (failure, obs, output) in zip(prompts, queue, strict=True):
        row = dict(question=old.s.h(text.encode()), answers={})
        if failure is not None:
            row["failure"] = failure
        else:
            for key, v in [("asked", output), ("erased", answer(obs, True))]:
                if isinstance(v, dict):
                    row["answers"][key] = v
                else:
                    row["answers"][key] = old.record(v, digest)
                    samples.extend((v.evidence, v.visual))
        rows.append(row)
    sync(cuda)
    cost = dict(open=opened - start, whole=finish - start, controls_and_hashes=perf_counter() - finish)
    return page, dict(camera=camera, queries=rows), samples, cost


def original_answers(rec):
    return {k: rec[k] for k in ("camera", "queries")}


def check_bytes(answers, samples, pixels):
    expected = set()
    for query in answers["queries"]:
        for out in query["answers"].values():
            if "failure" not in out:
                for k in ("evidence", "working"):
                    expected.add(out[k])
    for pin in expected:
        assert old.s.h(pixels.read(pin)) == pin
    return sum(
        digest(pic) not in expected or pixels.read(digest(pic)) != old.serialize(pic) for pic in samples
    )


def change(page, text, control, witness):
    """Change a drawing and ask again. Undo and compare both open pages."""
    site = page.drawings[0]
    key = page.slice(site, site + 1, original=True).cells[0]
    edit = next(g for g in witness.slice(0, len(witness)).cells if g.digest != key.digest)
    before = page.observe(text)
    other = witness.ask(control)
    fresh = page.replace(site, edit)
    after = fresh.observe(text)
    restored = fresh.replace(site, None)
    assert fresh.slice(site, site + 1).cells[0].digest == edit.digest
    assert (
        digest(page.slice(0, len(page), original=True))
        == digest(fresh.slice(0, len(page), original=True))
        == digest(restored.slice(0, len(page), original=True))
    )
    assert digest(page.slice(0, len(page))) == digest(restored.slice(0, len(page)))
    assert fresh.native.optical is restored.native.optical is page.native.optical
    assert fresh.native.field.region(0, len(page)) == page.native.field.region(0, len(page))
    assert before.head is not None
    difference = torch.any(before.optics != after.optics, dim=1).nonzero().flatten().tolist()
    assert difference == [site]

    def record(view, q):
        return old.record(view.observe(q).answer(view.execution), digest)

    left = record(page, text)
    right = record(fresh, text)
    recovered = record(restored, text)
    comparison = discrepancy(left, recovered)
    assert comparison["matched"] and old.record(before.answer(page.execution), digest) == left
    other_after = witness.ask(control)
    assert all(
        other[k] == other_after[k]
        for k in ("text", "start", "end", "unknown", "locations", "probability")
    )
    assert all(digest(other[k]) == digest(other_after[k]) for k in ("original", "visual"))
    return dict(
        site=site,
        edit=edit.digest,
        original=key.digest,
        changed=left != right,
        new_interval=(left["start"], left["stop"]) != (right["start"], right["stop"]),
        undo=comparison,
        observation_reused=True,
        second_intact=True,
    )


def transport(system):
    from radial import stream_exchange
    from PIL import Image, ImageDraw, ImageFont

    joint = old.lexicon()
    text, question = "Mina borrowed a green pencil at the library.", "What did Mina borrow?"
    raw = system.open(text)
    witness = raw.slice(0, len(raw))
    prompt = system.open(question)
    q = prompt.slice(0, len(prompt))

    def packet(glyphs):
        return stream_exchange.dumps(joint.encode(glyphs))

    observed = raw.ask(question)
    image = Image.new("L", (600, 60), 255)
    ImageDraw.Draw(image).text((12, 10), text, font=ImageFont.truetype("DejaVuSans.ttf", 24), fill=0)
    records = []
    for source in (text, witness, witness.framed(), packet(witness)):
        page = system.open(source)
        assert digest(page.slice(0, len(page))) == digest(witness)
        for query in (question, q, packet(q), q.framed()):
            # A picture supplied for the question uses the same camera first.
            if isinstance(query, bytes):
                qq = system.open(query)
                query = qq.slice(0, len(qq))
            result = page.ask(query)
            assert digest(result["visual"]) == digest(observed["visual"])
            records.append(dict(output=digest(result["visual"]), probability=result["probability"]))
    sample = system.open(image)
    output = sample.ask(q)
    reuse = system.open(packet(output["original"]))
    assert digest(reuse.slice(0, len(reuse))) == digest(output["original"])
    return dict(
        routes=len(records),
        same=all(r["output"] == records[0]["output"] for r in records),
        question=digest(q),
        passage=digest(witness),
        answer=records[0]["output"],
        photo_evidence=digest(output["original"]),
        reused=True,
    )


def panels(pin, freeze):
    meta = d.read(g.OUT, pin)
    index = {}
    for row in load_rows(g.TABLE, meta["ledger"]):
        if row["panel"] in PANELS:
            address = row["panel"], row["i"]
            assert index.setdefault(address, row["key"]) == row["key"]
    work = {
        "mixed": (m.PHOTOS, list(m.inputs(c.MIXED))),
        "ordinary": e.e.documents(freeze["bindings"]["panels"])["ordinary"],
    }
    assert [len(x[1]) for x in work.values()] == [1280, 770]
    return work, index


def run_panel(system, freeze, b, name, source, index, cuda):
    arm = b["arm"]
    dest = e.DEST / name / arm
    names = e.e.NAMES
    earlier = freeze["panels"][name][arm]["files"]
    address = load_rows(dest / names[0], earlier[names[0]])
    seen = set()
    edited = set()
    records = []
    times = []
    packages = 0
    coverage = Counter()
    with ZipFile(source[0]) as pages, ZipFile(dest / names[1]) as images:
        for n, ((i, face, mode, h, texts), item) in enumerate(zip(source[1], address, strict=True)):
            assert (i, face, mode, h) == (item["i"], item["face"], item["mode"], item["page"])
            book = index[name, i]
            tag = book, face, mode
            if not cuda and tag in seen:
                continue
            seen.add(tag)
            raw = pages.read(h)
            assert old.s.h(raw) == h and len(texts) == 2
            expected = original_answers(item) if cuda else old.apply(system.reader, raw, texts, digest)
            page, returned, samples, cost = capture(system, raw, texts, cuda)
            writing = discrepancy(returned, expected)
            changed = check_bytes(expected, samples, images) if cuda else None
            coverage.update(
                query.get("failure") or query["answers"]["asked"].get("failure", "answer")
                for query in returned["queries"]
            )
            drawings = page.drawings if page else ()
            edit = None
            if cuda and drawings and (book, face) not in edited:
                assert all(not v.get("failure") for v in returned["queries"])
                edit = change(
                    page, texts[0], "Who borrowed it?", system.open("Jess borrowed it last month.")
                )
                edited.add((book, face))
            if not cuda and page:
                for pic in [page.slice(0, len(page)), page.slice(0, len(page), original=True), *samples]:
                    read = system.open(pic)
                    assert digest(read.slice(0, len(read), original=True)) == digest(pic)
                    packages += 1
                # Pass the actual output back into the reader. No spelling step.
                if samples:
                    system.open(samples[0]).ask(texts[0])
            records.append(
                dict(
                    i=i,
                    page=h,
                    mode=mode,
                    face=face,
                    book=book,
                    ordinal=n,
                    cost=cost,
                    drawings=list(drawings),
                    check=writing,
                    bytes_changed=changed,
                    edit=edit,
                    actual=returned,
                )
            )
            times.append(cost)
            if not n % 256:
                print("checked", name, n + 1, writing, flush=True)
    assert len(records) == (len(source[1]) if cuda else len(seen))
    timing = {k: e.e.distribution([x[k] for x in times]) for k in times[0]}
    timing["whole"]["includes_first"] = True
    assert sum(coverage.values()) == 2 * len(records)
    edits = [z["edit"] for z in records if z["edit"]]
    summary = dict(
        sessions=len(records),
        requests=2 * len(records),
        coverage=coverage,
        sites=sum(len(x["drawings"]) for x in records),
        edits=len(edits),
        changed=sum(y["changed"] for y in edits),
        changed_interval=sum(y["new_interval"] for y in edits),
        groups=len(seen),
        returned_streams=packages,
        mismatch=sum(not z["check"]["matched"] for z in records),
        changed_bytes=sum(z["bytes_changed"] or 0 for z in records) if cuda else None,
        max_error=max(z["check"]["error"] for z in records),
        causes=sum((Counter(z["check"]["fields"]) for z in records), Counter()),
        timing=timing,
    )
    return records, summary


def run(pin, device):
    start = perf_counter()
    assert device in ("cuda", "cpu")
    cuda = device == "cuda"
    root = bounds(20 if cuda else 6, cuda)
    b, freeze, rel = bind(pin)
    work, index = panels(pin, freeze)
    output = PUBLIC / (device + ".json")
    table = HOME / (device + ".jsonl.gz")
    if output.exists() or table.exists():
        raise FileExistsError("Preserve the replay")
    with job(0.73) if cuda else nullcontext() as worker, torch.inference_mode():
        if cuda:
            assert worker.world == 1
        system = Surface(e.restore(b["arm"], rel, worker.device if cuda else "cpu"))
        assert system.inventory()["total"] == system.reader.entries == rel["sizes"][b["arm"]]["entries"]
        interface = None if cuda else transport(system)
        rows = []
        result = {}
        for p in PANELS:
            details, result[p] = run_panel(system, freeze, b, p, work[p], index, cuda)
            rows.extend(dict(panel=p, **z) for z in details)
        okay = all(not v["mismatch"] and not v["changed_bytes"] for v in result.values())
        record = save_rows(table, rows)
        metrics = device_cost(start, 3600) if cuda else receipt(root, start)
        write(
            output,
            dict(
                bindings=b,
                panels=result,
                transport=interface,
                matched=okay,
                device=device,
                cost=metrics,
                records=record,
                unit=os.environ["INVOCATION_ID"],
            ),
        )
        print(
            "verified",
            okay,
            "mismatches",
            [v["mismatch"] for v in result.values()],
            sha(output),
            flush=True,
        )


if __name__ == "__main__":
    os.umask(0o077)
    run(*sys.argv[1:])
