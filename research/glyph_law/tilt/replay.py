"""Replay order edits on a fixed, label-free census of written histories."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol import tilt as order
from equisymbol.continuation import History, Continuation
from research.glyph_law import emit, retention

page, steps, net = order.page, order.steps, order.net
src, old = emit.src, emit.old
ARM = "shared"
DIR = src.PUBLIC / "tilt"
PROTOCOL = "f7632d886609ecbf625b7ff28db966664bb58453a938a4e4d5180d5013833cc4"
COHORTS = dict(translations=("translations",), retention=("questions", "illustrated", "transfer"))
LIMIT = 64
EDIT = ("original", "exchange", "reverse")
METHOD = ("ordinary", "tilted")
ACTIONS = ("draw", "lift", "halt", "lookup", "field")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def address(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode())


def source_key(query):
    return address([x if isinstance(x, int) else x.digest for x in query.positions])


@lru_cache(maxsize=2048)
def image(glyph):
    # No camera, names, predicted labels or decoder weights required.
    hi = page.visual.glyph_views(glyph.anonymous())[0]
    return page.visual.coarse(hi[None]).tobytes()


@dataclass(frozen=True)
class Choice:
    page: page.Page
    prefix: tuple
    index: int
    pair: int
    number: int
    receipt: str
    source: str


def eligibility(answer, counts):
    if answer is None:
        counts["unavailable"] += 1
        return None
    events = answer.decisions.events
    found = None
    for i, e in enumerate(events[:-1]):
        if e.verb != net.LIFT or not 4 <= e.size <= 182:
            continue
        counts["possible_intervals"] += 1
        piece = answer.parts[i]
        assert isinstance(piece, page.Fragment) and not piece.stamps and len(piece.cells) == e.size
        tiles = piece.cells.cells
        coarse = tuple(map(image, tiles))
        for j in range(1, e.size - 2):
            counts["adjacent"] += 1
            if tiles[j] == tiles[j + 1]:
                counts["adjacent_equal"] += 1
                continue
            if coarse[j] == coarse[j + 1]:
                counts["adjacent_aliased"] += 1
                continue
            counts["adjacent_distinguished"] += 1
            if found is None:
                found = (i, j)
    counts["eligible" if found else "ineligible"] += 1
    return found


def stream(task, suite, registry, report, source):
    signals = report["outputs"][suite]
    rows = emit.load_rows(emit.raw(task, ARM, suite), signals["file"])
    if task == "translations":
        requests = map(emit.external.page, registry[suite])
    else:
        requests = old.sweep.verify(suite, source.cases(suite, old.sweep.TRANSFER), registry)
    for q, row in zip(requests, rows, strict=True):
        if task == "translations":
            assert row["id"] == q.uid
            data = row["reply"]
            answer = emit.external.record.read(q.page, data)
            assert emit.external.record.write(q.page, answer) == data
        else:
            assert row["uid"] == q.uid and row["continuation"] is None and row["visit"] is None
            data = row["call"]
            answer = retention.reader.recover(q, data)
            if answer is not None:
                assert old.record.write(q.page, answer) == data
        yield q, answer, row


def census(tr, ret, fit):
    reports = {}
    chosen = {}
    source = None
    model = emit.validated(ARM, fit)
    for task, pin in zip(COHORTS, (tr, ret), strict=True):
        reg, arms = emit.check(task, pin)
        spec = arms[ARM]
        assert spec["release"] == fit and spec["model"] == model
        if task == "retention":
            source = old.plan.Sources()
        for suite in COHORTS[task]:
            counts = Counter()
            suite_rows = chosen[suite] = []
            for number, (q, answer, row) in enumerate(stream(task, suite, reg, spec, source)):
                counts["total"] += 1
                pick = eligibility(answer, counts)
                if pick and len(suite_rows) < LIMIT:
                    i, j = pick
                    suite_rows.append(
                        Choice(
                            q.page, answer.parts[: i + 1], i, j, number, address(row), source_key(q.page)
                        )
                    )
            assert (
                counts["total"]
                == len(reg[suite])
                == counts["eligible"] + counts["ineligible"] + counts["unavailable"]
            )
            assert counts["adjacent"] == sum(
                counts[k] for k in ("adjacent_equal", "adjacent_aliased", "adjacent_distinguished")
            )
            assert len(suite_rows) == min(counts["eligible"], LIMIT)
            reports[suite] = dict(
                counts=dict(counts),
                selected=len(suite_rows),
                answers=spec["outputs"][suite]["file"],
                positions=[[t.number, t.index, t.pair, t.receipt, t.source] for t in suite_rows],
            )
            print(suite, counts, len(suite_rows), flush=True)
    return dict(fit=fit, weights=model, translations=tr, retention=ret, suites=reports), chosen


def histories(sample):
    tiles = sample.prefix[-1].cells.cells
    j = sample.pair
    assert 0 < j < len(tiles) - 2 and image(tiles[j]) != image(tiles[j + 1])
    swap = list(tiles)
    swap[j], swap[j + 1] = swap[j + 1], swap[j]
    variants = (tiles, tuple(swap), (tiles[0], *reversed(tiles[1:-1]), tiles[-1]))
    return {
        label: (*sample.prefix[:-1], page.Fragment(page.Folio(group)))
        for label, group in zip(EDIT, variants, strict=True)
    }


def reference(raw):
    # Integer weighted sum without prefix or moment recurrences.
    a = raw.numpy()
    n = len(a)
    s = a.sum(axis=0, dtype=np.int64)
    plain = s.astype(np.float32) / np.float32(n) / np.float32(255)
    if n < 4:
        centre = plain
    else:
        q = 4 * (n - 3)
        weights = np.array([q, *(q + 2 * i + 1 - n for i in range(1, n - 1)), q], dtype=np.int64)
        assert weights.sum() == q * n
        centre = (np.dot(weights, a.astype(np.int64)) / (255 * q * n)).astype(np.float32)
    return tuple(
        torch.stack((raw[0].float() / 255, torch.from_numpy(v), raw[-1].float() / 255))
        for v in (plain, centre)
    )


def max_error(a, b):
    return float((a.double() - b.double()).abs().max())


def commit(raw):
    # A real interval inside a longer row. Two extra endpoints deliberately
    # differ so an inclusive/exclusive discrepancy cannot silently disappear.
    n = len(raw)
    data = torch.cat((255 - raw[-1:], raw, 255 - raw[:1]), dim=0)[None]
    interval = order.Intervals(data)
    a, b = torch.tensor([1]), torch.tensor([n])
    pointer = steps.Address(a, b, None, None, None, None)
    t = steps.Turn(torch.tensor([net.LIFT]), None, raw[:1], pointer)
    view = interval.view(a[:, None], b[:, None])
    item = interval.commit(t)
    assert item.event.item() == net.INK and item.width.item() == n and torch.equal(view, item.ink)
    return view[0, 0]


def inputs(eye, prefix):
    canvases = (page.feedback(eye, prefix, "cpu"), order.feedback(eye, prefix, "cpu"))
    plain, tilt = canvases
    assert torch.equal(plain.event, tilt.event) and torch.equal(plain.width, tilt.width)
    assert torch.equal(plain.ink[:, :, [0, 2]], tilt.ink[:, :, [0, 2]])
    assert torch.equal(plain.ink[plain.width < 4], tilt.ink[plain.width < 4])
    assert (tilt.ink >= 0).all() and (tilt.ink <= 1).all()
    movement = max_error(plain.ink, tilt.ink)
    # Two roundings in ordinary, one final binary32 in tilted.
    assert movement <= 1 / 16 + 2**-22
    last = None
    for i, part in enumerate(prefix):
        if isinstance(part, int):
            assert not tilt.ink[0, i].any()
            continue
        if part.stamps:
            assert len(part.cells) == 1
            raw = page.read_bytes(part.cells.cells[0])
        else:
            raw = b"".join(map(image, part.cells.cells))
        values = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, net.AREA))
        assert values.shape == (len(part.cells), net.AREA)
        originals = reference(values)
        for canvas, expected in zip(canvases, originals, strict=True):
            assert torch.equal(canvas.ink[0, i], expected)
        if not part.stamps:
            assert torch.equal(commit(values), originals[1])
        last = raw
    return canvases, movement, digest(last)


def event_key(verb, begin, end, ink):
    return dict(
        action=ACTIONS[verb], begin=begin, end=end, drawing=digest(ink) if ink is not None else None
    )


def response(model, seen, canvas):
    memory = model.encode(*seen)
    h, _ = model.decode(memory, steps.append(steps.fresh(1, "cpu"), canvas))
    last = h[:, -1:].contiguous()
    probs = model.verbs(memory, last).double().softmax(-1).reshape(-1)
    assert probs.numel() == 5 and torch.isfinite(last).all() and torch.isfinite(probs).all()
    act = steps.decide(model, memory, last, torch.ones(1, dtype=torch.bool))
    event = steps.collect([act], 4096)[0].events[0]
    assert int(probs.argmax()) == event.verb
    key = event_key(event.verb, event.begin, event.end, event.ink)
    return dict(
        next=key,
        state=digest(last.numpy().tobytes()),
        view=digest(canvas.ink.numpy().tobytes()),
        probabilities=probs.tolist(),
    ), (canvas.ink, last.clone(), probs)


def contrast(a, b):
    (x, v1), (y, v2) = a, b
    u, v = x["next"], y["next"]
    lift = u["action"] == v["action"] == "lift"
    draw = u["action"] == v["action"] == "draw"
    return dict(
        view=max_error(v1[0], v2[0]),
        state=max_error(v1[1], v2[1]),
        tv=float((v1[2] - v2[2]).abs().sum() / 2),
        decision=u != v,
        action=u["action"] != v["action"],
        lifted=lift,
        drawn=draw,
        address=lift and u != v,
        drawing=draw and u != v,
    )


def prepare(query):
    r = query.positions
    assert r[:2] == (page.START, page.USER)
    cut = r.index(page.END)
    question = page.Folio(r[2:cut])
    source = page.Folio(r[cut + 2 : -2]) if r[cut + 1] == page.SOURCE else None
    assert page.Page.query(question, passage=source) == query
    return question, source


def reenter(pipe, query, prefix, expected):
    flat = page.Folio(tuple(g for p in prefix if isinstance(p, page.Fragment) for g in p.cells.cells))
    past = History(flat, tuple(page.boundary(prefix)["events"]))
    assert page.reenter(past.visual, past.boundaries) == prefix
    q, src = prepare(query)
    calls = []
    for use in (False, True):
        t0 = perf_counter()
        out = pipe.write(
            q, src, maximum=min(24, 2048 - len(prefix)), pictures_only=True, history=past, cache=use
        )
        elapsed = perf_counter() - t0
        r = out.reply
        assert r.trace["prior"] == len(prefix) and r.trace["events"]
        actions = []
        at = 0
        for row in r.trace["events"]:
            assert at == row["offset"]
            cells = r.visual.cells[at : at + row["width"]]
            drawing = None
            if row["verb"] == net.DRAW:
                drawing = page.read_bytes(cells[0])
                assert len(cells) == 1
            elif row["verb"] == net.LIFT:
                assert cells == query.positions[row["begin"] : row["end"] + 1]
            else:
                assert not cells
            at += len(cells)
            actions.append(event_key(row["verb"], row.get("begin"), row.get("end"), drawing))
        assert len(r.visual) == at
        calls.append((dict(events=actions, pixels=r.visual.fingerprint, stop=r.stop, cells=at), elapsed))
    a, b = (row for row, _ in calls)
    eq = {key: a[key] == b[key] for key in a}
    return dict(
        equal=eq,
        first=[a["events"][0] == expected, b["events"][0] == expected],
        recomputed=a,
        cached=b,
        seconds=[elapsed for _, elapsed in calls],
    )


def one(sample, pipes, first):
    writer = pipes[0].writer.writer
    t0 = perf_counter()
    seen = page.observe(writer.camera, [sample.page], "cpu")
    groups = histories(sample)
    assert groups["original"] == sample.prefix
    entries = {}
    pages = {}
    for name, parts in groups.items():
        frames, drift, summary = inputs(writer.camera, parts)
        entries[name] = frames
        pages[name] = dict(raw=parts[-1].cells.fingerprint, coarse=summary, movement=drift)
    t1 = perf_counter()
    outcomes = {}
    for method_index, method in enumerate(METHOD):
        outcomes[method] = {
            variant: response(writer.model, seen, stack[method_index])
            for variant, stack in entries.items()
        }
    t2 = perf_counter()
    pairs = {f"{m}_{v}": contrast(x["original"], x[v]) for m, x in outcomes.items() for v in EDIT[1:]}
    pairs["original_change"] = contrast(outcomes["ordinary"]["original"], outcomes["tilted"]["original"])
    for v in EDIT[1:]:
        assert pairs[f"ordinary_{v}"]["view"] == 0
    checks = {}
    if first:
        for pipe, name in zip(pipes, METHOD, strict=True):
            for variant, parts in groups.items():
                checks[f"{name}_{variant}"] = reenter(
                    pipe, sample.page, parts, outcomes[name][variant][0]["next"]
                )
    return dict(
        row=sample.number,
        index=sample.index,
        pair=sample.pair,
        width=len(sample.prefix[-1].cells),
        input=sample.source,
        reply=sample.receipt,
        edits=pages,
        variants={m: {v: x[0] for v, x in group.items()} for m, group in outcomes.items()},
        effects=pairs,
        continuations=checks,
        preparation=t1 - t0,
        decoding=t2 - t1,
        api=perf_counter() - t2,
    )


def summarize(rows):
    if not rows:
        return dict(n=0)
    parts = {}
    for name in rows[0]["effects"]:
        block = [r["effects"][name] for r in rows]
        stats = {}
        for key in ("view", "state", "tv"):
            x = [d[key] for d in block]
            stats[key] = dict(
                positive=sum(v > 0 for v in x),
                median=float(np.median(x)),
                maximum=max(x),
                smallest=min((v for v in x if v > 0), default=None),
            )
        stats.update(
            {
                k: sum(b[k] for b in block)
                for k in ("decision", "action", "lifted", "address", "drawn", "drawing")
            }
        )
        assert stats["decision"] == stats["action"] + stats["address"] + stats["drawing"]
        parts[name] = stats
    calls = [case for r in rows for case in r["continuations"].values()]
    reversal = [r["edits"]["original"]["raw"] == r["edits"]["reverse"]["raw"] for r in rows]
    identical = [r["edits"]["original"]["coarse"] == r["edits"]["reverse"]["coarse"] for r in rows]
    assert all(not same or equal for same, equal in zip(reversal, identical, strict=True))
    mixed = sum(
        1
        for r in rows
        if r["edits"]["original"]["coarse"] != r["edits"]["reverse"]["coarse"]
        and not r["effects"]["tilted_reverse"]["view"]
    )
    return dict(
        n=len(rows),
        effects=parts,
        widths=dict(sorted(Counter(row["width"] for row in rows).items())),
        reversal_same_raw=sum(reversal),
        reversal_same_view_input=sum(identical),
        distinct_reversals_colliding=mixed,
        max_movement=max(p["movement"] for r in rows for p in r["edits"].values()),
        api=dict(
            calls=2 * len(calls),
            agree_first=sum(sum(c["first"]) for c in calls),
            cached_vs_recomputed=len(calls),
            agree=sum(all(c["equal"].values()) for c in calls),
            lifted=sum(event["action"] == "lift" for c in calls for event in c["cached"]["events"]),
        ),
        times={key: sum(row[key] for row in rows) for key in ("preparation", "decoding", "api")},
    )


def eligible(totals):
    if not totals["n"]:
        return False
    x = totals["effects"]
    c = totals["api"]
    return (
        all(
            not (x[k]["state"]["positive"] or x[k]["tv"]["positive"] or x[k]["decision"])
            for k in ("ordinary_exchange", "ordinary_reverse")
        )
        and x["tilted_exchange"]["view"]["positive"] == totals["n"]
        and x["tilted_exchange"]["tv"]["positive"] > 0
        and c["calls"] == c["agree_first"]
        and c["agree"] == c["cached_vs_recomputed"]
    )


def binding():
    return {
        path: emit.sha(Path(path))
        for path in (
            "research/glyph_law/tilt/replay.py",
            "equisymbol/continuation.py",
            "equisymbol/tilt.py",
            "equisymbol/pipeline.py",
            "radial/stream_written_page.py",
            "radial/stream_visible_steps.py",
            "radial/stream_page_fill.py",
            "radial/stream_reading_pixels.py",
            "radial/ilm/surfaces.py",
            "radial/ilm/redraw.py",
            "research/glyph_law/emit.py",
            "research/glyph_law/retention.py",
            "research/read_stream_written_answers.py",
            "research/stream_written_cases.py",
            "research/emit_ilm_external.py",
        )
    }


@torch.inference_mode()
def main(tr, ret, fit):
    t0 = perf_counter()
    root = src.bounds(8, False)
    assert emit.sha(DIR / "protocol.md") == PROTOCOL
    names = [DIR / f for f in ("sample.json", "rows.jsonl.gz", "result.json")]
    if any(p.exists() for p in names):
        raise FileExistsError("Completed or partial release")
    torch.set_float32_matmul_precision("highest")
    code = binding()
    inputs, selection = census(tr, ret, fit)
    inputs.update(protocol=PROTOCOL, software=code)
    emit.write(names[0], inputs)
    seal = emit.sha(names[0])
    print("sample before restore", seal, flush=True)
    image.cache_clear()
    t1 = perf_counter()
    shared, counts = emit.restore(ARM, fit, "cpu")
    normal = Continuation(shared)
    pipes = (normal, order.tilt(normal))
    t2 = perf_counter()
    out = []
    for title, group in selection.items():
        for i, sample in enumerate(group):
            out.append(dict(suite=title, **one(sample, pipes, i == 0)))
        print("done", title, len(group), round(perf_counter() - t0, 3), flush=True)
    rows = emit.save_rows(names[1], out)
    by = {k: summarize([row for row in out if row["suite"] == k]) for k in selection}
    totals = summarize(out)
    limits = dict(
        seconds=perf_counter() - t0,
        census=t1 - t0,
        restore=t2 - t1,
        cpu=sorted(os.sched_getaffinity(0)),
        peak=int((root / "memory.peak").read_text()),
        swap=int((root / "memory.swap.peak").read_text()),
    )
    assert (
        seal == emit.sha(names[0])
        and code == binding()
        and not limits["swap"]
        and limits["seconds"] < 5400
    )
    emit.write(
        names[2],
        dict(
            sample=seal,
            rows=rows,
            model=counts,
            suites=by,
            all=totals,
            cost=limits,
            mechanism=eligible(totals),
            exceptions=0,
            default_changed=False,
        ),
    )
    print("terminal", emit.sha(names[2]), eligible(totals), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
