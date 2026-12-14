"""CPU reproduction, prefix surgery and ordinary command-line checks without test labels."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import json
from contextlib import contextmanager
from unittest.mock import patch
import os
import subprocess
import sys
from time import perf_counter
import torch

from radial import stream_written_page as ink, stream_visible_steps as step
from radial import stream_written_log as wire, stream_written_cache as optical
from radial import stream_ink_sheet as picture, stream_unlabelled_reader as capture
from radial.stream_folio import Folio, Glyph
from research import stream_written_cases as plan, emit_stream_written_answers as released
from research import read_stream_written_answers as reader, audit_stream_written_sources as sweep
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows

PUBLIC = plan.POLICY.parent / "replay"
PRIVATE = plan.FOLDER.parent / "replay"
POLICY = "db02a8d1b40e0649eda8a564ae01fad2e7b3be009ab2f579e3a6a62d18816bc6"
RESULT = PUBLIC / "result.json"
TRACES = PUBLIC / "probes.jsonl.gz"
CODE = (
    "research/replay_stream_written_state.py",
    "radial/read_glyphs.py",
    "radial/answer_page.py",
    "radial/stream_ink_sheet.py",
    "radial/stream_written_page.py",
    "radial/stream_written_log.py",
    "radial/stream_written_cache.py",
    "radial/stream_visible_steps.py",
    "radial/stream_visible_reply.py",
)
CPU = torch.device("cpu")


def identities():
    ordinary = {}
    paragraphs = {}
    for p in plan.exam_rows():
        ordinary.setdefault((p["task"], p["language"]), p["id"])
        if p["task"] == "mlqa":
            paragraphs.setdefault(p["language"], p["id"])
    _, q, _ = plan.books.projections(plan.transfer.SHEETS)
    forward = {}
    for i, row in enumerate(q):
        if not row["reverse"]:
            forward.setdefault(row["language"], i)
    examples = [f"{i}/{layout}" for i in forward.values() for layout in plan.books.LAYOUTS]
    _, admission = plan.transfer.requests(sweep.TRANSFER)
    origins = {}
    for row in admission["cases"]:
        origins.setdefault((row["track"], row["language"]), row["rank"])
    selected = [
        f"{r}/{i}/{mode}/0"
        for r in origins.values()
        for i in (0, 1)
        for mode in ("pictures", "exchange")
    ]
    return dict(
        exam=list(ordinary.values()),
        questions=list(paragraphs.values()),
        illustrated=examples,
        transfer=selected,
    )


def registered(registry):
    gen = plan.Sources()
    for suite, ids in identities().items():
        pending = set(ids)
        assert len(ids) == len(pending)
        for q, signed in reader.source_items(suite, registry, gen):
            if q.uid in pending:
                pending.remove(q.uid)
                yield suite, q, reader.recover(q, signed["call"])
            if not pending:
                break
        if pending:
            raise ValueError("Missing panel members")


def signature(e):
    return e.verb, e.begin, e.end


def event_id(e):
    return *signature(e), e.ink


def compare(a, b):
    """Score geometry, action sequence, output and shades separately."""
    first = a.decisions.events
    second = b.decisions.events
    same = list(map(signature, first)) == list(map(signature, second))
    diff = changed = None
    if same:
        raw = [
            abs(x - y)
            for k, z in zip(first, second, strict=True)
            if k.ink is not None
            for x, y in zip(k.ink, z.ink, strict=True)
        ]
        diff = max(raw, default=0)
        changed = sum(x != 0 for x in raw)
    return dict(
        engine=bool(same and a.stop == b.stop),
        verb=[e.verb for e in first] == [e.verb for e in second],
        stop=a.stop == b.stop,
        width=len(a.cells) == len(b.cells),
        identical=a.cells == b.cells,
        exact=bool(a.cells == b.cells and same and a.stop == b.stop),
        maximum=diff,
        changed=changed,
        other=b.cells.fingerprint,
        end=b.stop,
    )


def candidate(net, mem, h):
    last = h[:, -1:]
    turn = step.decide(net, mem, last, torch.ones(1, device=h.device, dtype=torch.bool))
    event = step.collect([turn], 4096)[0].events[0]
    probs = net.verbs(mem, last).double().softmax(-1).flatten()
    p = (net.paint(net.stroke(last)) * 255).round().to(torch.int16)
    return event, probs, p


def intervene(net, mem, canvas, altered):
    responses = []
    for view in (canvas, altered):
        h, _ = net.decode(mem, view)
        responses.append(candidate(net, mem, h))
    (gold, p, a), (now, q, b) = responses
    return dict(
        ink=float((altered.ink - canvas.ink).abs().max()),
        total_variation=float((p - q).abs().sum() / 2),
        pixels=int((a != b).sum()),
        max_shade=int((a - b).abs().max()),
        route=signature(now) != signature(gold),
        actual=event_id(now) != event_id(gold),
        verb=gold.verb,
        after=now.verb,
    )


def export(parts):
    page = Folio(tuple(g for p in parts if isinstance(p, ink.Fragment) for g in p.cells.cells))
    doc = picture.sheet(page)
    copy = plan.app.stream(doc, None)
    assert page.strip_labels() == copy and len(page) > 0
    manifest = json.dumps(ink.boundary(parts), separators=(",", ":")).encode()
    back = ink.reenter(copy, json.loads(manifest))
    assert parts == back
    return back, doc, manifest


def erase(fragment):
    cells = fragment.cells.cells
    white = Folio(tuple(Glyph(g.width, g.height, b"\xff" * (g.width * g.height * 4)) for g in cells))
    return ink.Fragment(white, fragment.stamps)


def permute(fragment):
    x = fragment.cells.cells
    if len(x) < 4:
        raise ValueError("Select a real interior")
    return ink.Fragment(Folio((x[0], *x[-2:0:-1], x[-1])), fragment.stamps)


def replace_last(net, prior, part):
    now = ink.feedback(net.camera, (part,), CPU)
    copy = step.append(ink.pen.Canvas(*(t[:, :-1] for t in prior)), now)
    assert torch.equal(prior.width, copy.width) and torch.equal(prior.event, copy.event)
    return copy


def restored(net, mem, direct, parts):
    back, doc, manifest = export(parts)
    prior = step.append(step.fresh(1, CPU), ink.feedback(net.camera, back, CPU))
    restored = intervene(net.model, mem, direct, prior)
    assert all(torch.equal(x, y) for x, y in zip(direct, prior, strict=True))
    assert not restored["actual"] and restored["total_variation"] == 0
    ablated = replace_last(net, prior, erase(back[-1]))
    return dict(
        html=sha256(doc).hexdigest(),
        boundaries=sha256(manifest).hexdigest(),
        reset=restored,
        white=intervene(net.model, mem, prior, ablated),
    )


def states(net, page, result):
    seen = ink.observe(net.camera, [page], CPU)
    stamps = (seen.pixels[..., 128:] * 255).round().byte()
    mem = net.model.encode(*seen)
    full = short = step.fresh(1, CPU)
    past = None
    stats = Counter(available=int(mem.cells.sum()), tested=0)
    probes = {}
    flips = []
    frozen = step.predict(net.model, *seen, maximum=len(result.decisions.events) or 1)

    def replay_memory():
        return step.append(full, step.feed(stamps, increment))

    assert [event_id(a) for a in result.decisions.events] == [event_id(a) for a in frozen[0].events][
        : len(result.decisions.events)
    ]
    rows = []
    for i, event in enumerate(result.decisions.events):
        h, past = net.model.decode(mem, short, past=past, cache=True)
        ref, _ = net.model.decode(mem, full)
        increment = step.decide(net.model, mem, h[:, -1:], torch.ones(1, dtype=torch.bool))
        fast = step.collect([increment], 4096)[0].events[0]
        if event_id(event) != event_id(fast):
            raise ArithmeticError("Online history does not reproduce CPU output")
        other, prob, y = candidate(net.model, mem, ref)
        chosen, base, x = candidate(net.model, mem, h)
        assert event_id(chosen) == event_id(event)
        diff = (net.model.verbs(mem, ref[:, -1:]) - net.model.verbs(mem, h[:, -1:])).abs()
        assert diff.isfinite().all()
        rows.append(
            dict(
                verb=event.verb,
                drift=float(diff.max()),
                tv=float((base - prob).abs().sum() / 2),
                shade=int((x - y).abs().max()),
                route=signature(event) == signature(other),
                exact=event_id(event) == event_id(other),
            )
        )
        stats["tested"] += 1
        if event.verb == ink.pen.LIFT:
            assert event.next_bound is None or event.next_bound < event.address
            stats["lifts"] += 1
            stats["inspected"] += event.inspected
            stats["possible"] += stats["available"]
        if i + 1 == len(result.decisions.events):
            break
        full = replay_memory()
        short = ink.pen.Canvas(*(a[:, -1:] for a in full))
        part = result.parts[i]
        if not isinstance(part, ink.Fragment):
            continue
        kind = "draw" if part.stamps else "lift"
        if kind not in probes:
            probes[kind] = dict(index=i, **restored(net, mem, full, result.parts[: i + 1]))
        if len(part.cells) >= 4:
            twin = permute(part)
            state = replace_last(net, full, twin)
            response = intervene(net.model, mem, full, state)
            flips.append(dict(index=i, width=len(part.cells), different=part != twin, **response))
    return dict(trace=rows, counts=dict(stats), probes=probes, permutations=flips)


@contextmanager
def no_names():
    def forbidden(*args, **kwargs):
        raise AssertionError("A displayed picture should suffice")

    with patch.object(ink.visual.Interpreter, "load", forbidden), patch.object(
        plan.app, "lexicon", forbidden
    ), patch.object(ink, "interpret", forbidden):
        yield


def process(output, release, max_events, pictures_only, initial):
    args = [
        sys.executable,
        "-m",
        "radial.write_glyphs",
        "--output",
        str(output),
        "--limit",
        str(max_events),
        "--release",
        release,
        "--stream",
        str(output.parent / "question.html"),
        "--source-stream",
        str(output.parent / "passage.html"),
        "--device",
        "cpu",
        "--threads",
        "1",
    ]
    if initial:
        args += [
            "--prefix",
            str(output.parent / "prefix.html"),
            "--boundaries",
            str(output.parent / "events.json"),
        ]
    if pictures_only:
        args.append("--pictures-only")
    began = perf_counter()
    p = subprocess.run(
        args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, timeout=480
    )
    elapsed = perf_counter() - began
    if p.returncode != 0:
        raise RuntimeError(
            f"{output.name} exited {p.returncode}, log digest " + sha256(p.stderr).hexdigest()
        )
    files = read(output / "answer.json")
    assert files["release"] == release and files["library"] is None
    for name, digest in files["files"].items():
        assert sha(output / name) == digest
    have = set(files["files"])
    if pictures_only:
        assert not any(k in files for k in ("text", "view", "minimum")) and not any(
            n.endswith(".eqg") for n in have
        )
    else:
        assert all(k in files for k in ("text", "view", "minimum"))
    n = files["glyphs"]
    page = Folio(()) if not n else picture.unpack((output / "answer.html").read_bytes()).strip_labels()
    assert len(page) == n and page.fingerprint == files["sha256"]
    bounds = read(output / "boundaries.json")
    parts = ink.reenter(page, bounds)
    return (
        files,
        parts,
        dict(
            wall=elapsed,
            clock=files["seconds"],
            record=sha(output / "answer.json"),
            pixels=page.fingerprint,
            private={k: v for k, v in files["files"].items() if k.startswith("answer")},
        ),
    )


def same_output(response, record, parts):
    delivered = response.trace()
    fields = ("verb", "offset", "width", "begin", "end")
    expected = [[item.get(k) for k in fields] for item in delivered]
    received = [[item.get(k) for k in fields] for item in record["events"]]
    return record["end"] == response.stop and expected == received and parts == response.parts


def commands(net, q, answer, release):
    page = q.page
    folder = PRIVATE / "cli"
    folder.mkdir(parents=True, exist_ok=False)
    question, doc = reader.earlier.page_parts(page)
    for k, x in [("question", question), ("passage", doc)]:
        (folder / (k + ".html")).write_bytes(picture.sheet(x))

    def fetch(k):
        return plan.app.stream((folder / (k + ".html")).read_bytes(), None)

    with no_names():
        copy = ink.Page.query(fetch("question"), passage=fetch("passage"))
        assert copy == page
        second = net.write(copy, maximum=q.limit)
    runs = {"no_names": compare(answer, second)}
    end = next((i for i, x in enumerate(answer.parts, 1) if isinstance(x, ink.Fragment)), None)
    for label in ("raw", "resume", "read"):
        limit = q.limit
        expected = answer
        if label == "resume":
            if not end or end >= limit:
                runs[label] = None
                continue
            back, doc, manifest = export(answer.parts[:end])
            (folder / "prefix.html").write_bytes(doc)
            (folder / "events.json").write_bytes(manifest)
            limit -= end
            with no_names():
                expected = net.write(copy, prefix=back, maximum=limit)
            original = answer.decisions.events[end:]
            subset = ink.Answer.render(copy, step.Emission(original, answer.stop))
            runs["continued"] = compare(subset, expected)
        record, parts, r = process(folder / label, release, limit, label != "read", label == "resume")
        assert record["prior_events"] == (end if label == "resume" else 0)
        runs[label] = dict(exact=same_output(expected, record, parts), **r)
    return runs


def public_prompt(suite, question, gpu, net, cache):
    row = dict(suite=suite, uid=question.uid, missing=question.page is None)
    if not question.page:
        assert gpu is None
        return row, None
    page = question.page
    opt = dict(maximum=question.limit)
    row["source"] = wire.original(page)
    row["length"] = len(page.positions)
    start = perf_counter()
    cpu_reply = net.write(page, **opt)
    row["wall"] = perf_counter() - start
    row["bytes"] = cpu_reply.cells.fingerprint
    row["events"] = len(cpu_reply.decisions.events)
    row["stop"] = cpu_reply.stop
    row["gpu"] = compare(cpu_reply, gpu)
    for mode, make in [
        ("full", lambda: net.write(page, cache=False, **opt)),
        ("all", lambda: net.write(page, full=True, **opt)),
        ("reuse", lambda: cache.write_batch(net, [page], **opt)[0]),
    ]:
        start = perf_counter()
        answer = make()
        row[mode] = dict(wall=perf_counter() - start, **compare(cpu_reply, answer))
    row.update(states(net, page, cpu_reply))
    return row, cpu_reply


def summarize(records):
    have = [r for r in records if not r["missing"]]
    counts = Counter()
    for r in have:
        counts.update(r["counts"])
    common = [t for r in have for t in r["trace"]]
    variants = {}
    for k in ("gpu", "full", "all", "reuse"):
        v = [r[k] for r in have]
        variants[k] = dict(
            answers=len(v),
            **{
                field: sum(int(m[field]) for m in v)
                for field in ("engine", "verb", "width", "stop", "identical", "exact")
            },
            maximum=max((m["maximum"] or 0 for m in v), default=0),
        )
    probes = {}
    for k in ("draw", "lift"):
        rows = [r["probes"][k]["white"] for r in have if k in r["probes"]]
        probes[k] = dict(
            n=len(rows),
            **{
                f: sum(bool(m[f]) for m in rows)
                for f in ("ink", "total_variation", "route", "pixels", "actual")
            },
        )
    swaps = [v for r in have for v in r["permutations"]]
    return dict(
        total=len(records),
        missing=len(records) - len(have),
        single_cpu=sum(r["wall"] for r in have),
        clamped=dict(
            events=len(common),
            maximum=float(max((r["drift"] for r in common), default=0)),
            route=sum(r["route"] for r in common),
            exact=sum(r["exact"] for r in common),
            max_tv=max((r["tv"] for r in common), default=0),
        ),
        probes=probes,
        permutations=dict(
            events=len(swaps),
            different=sum(v["different"] for v in swaps),
            measured=sum(v["ink"] != 0 for v in swaps),
            action=sum(v["actual"] for v in swaps),
        ),
        counts=dict(counts),
        variants=variants,
    )


@torch.inference_mode()
def main(freeze):
    started = perf_counter()
    root = cpu()
    if not __debug__ or sha(PUBLIC / "protocol.md") != POLICY:
        raise ValueError("Check release")
    if PRIVATE.exists() or RESULT.exists() or TRACES.exists():
        raise FileExistsError(PRIVATE)
    spec, registry = released.live(freeze, verify_weights=True)
    start = perf_counter()
    net = ink.Writer.load(spec["fit"])
    cache = optical.CameraCache(net.camera)
    wall = perf_counter() - start
    weights, _ = ink.release(spec["fit"])
    camera = ink.ROOT / capture.CAMERA
    assets = dict(
        weights=weights.stat().st_size,
        camera=camera.stat().st_size,
        camera_pin=sha(camera),
        parameters=net.model.sizes(),
        optics=sum(x.numel() for x in net.camera.parameters()),
    )
    runs = []
    probes = None
    for suite, question, gpu in registered(registry):
        record, actual = public_prompt(suite, question, gpu, net, cache)
        runs.append(record)
        if suite == "transfer" and probes is None:
            assert question.uid.endswith("/0/pictures/0")
            probes = commands(net, question, actual, spec["fit"])
        if len(runs) % 4 == 0:
            print("Verified", len(runs), round(perf_counter() - started, 2), flush=True)
    summary = summarize(runs)
    checks = dict(
        free=all(v["exact"] == len(runs) for v in summary["variants"].values()),
        clamped=summary["clamped"]["exact"] == summary["clamped"]["events"],
        prefix=all(v["n"] for v in summary["probes"].values()),
        changed=any(v["actual"] for v in summary["probes"].values()),
        commands=all(
            probes.get(k) is not None and probes[k]["exact"]
            for k in ("no_names", "raw", "resume", "read", "continued")
        ),
    )
    out = dict(
        freeze=freeze,
        fit=spec["fit"],
        policy=POLICY,
        files={k: sha(k) for k in CODE},
        analysis=summary,
        requirements=checks,
        passed=all(checks.values()),
        cli=probes,
        inventory=assets,
        load=wall,
        ledger=save_rows(TRACES, runs),
        cost=receipt(root, started),
    )
    assert out["cost"]["swap_bytes"] == 0 and out["cost"]["seconds"] < 5400
    write(RESULT, out)
    print("Re-entry", sha(RESULT), summary["variants"], checks, out["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
