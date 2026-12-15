"""Replay sealed translations with an anonymous, editable prefix on one CPU.

Run only after closing the five original output releases. No answer labels.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import subprocess
import sys
from time import perf_counter

from safetensors.torch import save_file
import torch

from equisymbol.continuation import Continuation, History
from radial import stream_written_page as native
from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import sheet, unpack
from research.glyph_law import emit, inputs as src
from research.glyph_law.inputs import reserve
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

TASK = "translations"
PUBLIC = src.PUBLIC / "reentry"
LOCAL = src.LOCAL / "reentry"
RULE = "b70029535760cc213d57fc85f5d402258e43820d0a2766dda537560f19f8c4a7"
SEARCH = "452e939871ec7a6aa74ccbd53ae33053a0342c8cc62b6ca2340df303da77ab1b"
LENGTH, THROUGH = 64, 4
CATEGORICAL = ("shared", "dense")
MODULES = [
    "research/glyph_law/reentry.py",
    "equisymbol/continuation.py",
    "equisymbol/continue_ink.py",
    "equisymbol/stream.py",
    "equisymbol/vision.py",
    "equisymbol/pipeline.py",
    "radial/stream_folio.py",
    "radial/stream_ink_sheet.py",
    "radial/stream_visible_steps.py",
    "radial/glyph_law.py",
    "radial/ilm/focus.py",
    "radial/ilm/redraw.py",
    "radial/ilm/surfaces.py",
]


def selection(questions):
    meta = reserve.verify(src.PANEL)
    file = reserve.SOURCE / "diagnostics.json"
    assert sha(file) == meta["files"]["diagnostics"]
    subset = read(file)
    assert len(subset) == len(set(subset)) == 512
    assert [q["id"] for q in questions if q["id"] in set(subset)] == subset
    assert [questions[i]["id"] for j in (0, 1024) for i in range(j, j + 256)] == subset
    return {
        subset[g * 256 + 2 * i + d]: dict(corpus=c, target=lang, index=i)
        for g, c in enumerate(("opus", "flores"))
        for i in range(8)
        for d, lang in enumerate(("en", "zh"))
    }


def stamp_positions(events):
    n = 0
    for event in events:
        if event == "stamp":
            yield n
            n += 1
        elif isinstance(event, int):
            n += event


def swap_last(h, bank):
    index = list(stamp_positions(h.events))
    if not index:
        return None, None
    i = index[-1]
    raw = bytes(255 - b for b in native.read_bytes(h.visual.cells[i]))
    alt = h.replace(i, native.square(raw))
    assert alt.events == h.events and h.visual != alt.visual
    return alt, dict(index=i, in_bank=raw in bank)


@dataclass
class Observation:
    history: History
    stop: str
    trace: list
    seconds: float | None = None

    @property
    def physical(self):
        return (self.history, self.stop)

    @property
    def details(self):
        # A lift of two equal images at two different sites is distinguishable.
        return tuple((d["verb"], d.get("begin"), d.get("end")) for d in self.trace)

    def log(self, start):
        return dict(
            stop=self.stop, elapsed=self.seconds, trace=self.trace, files=persist(self.history, start)
        )

    @classmethod
    def gpu(cls, q, row):
        page = emit.external.page(q).page
        a = emit.external.record.read(page, row["reply"])
        if len(a.decisions.events) > LENGTH:
            a = native.Answer.render(
                page, native.sampling.Emission(a.decisions.events[:LENGTH], "limit")
            )
        h = History(a.cells.strip_labels(), tuple(native.boundary(a.parts)["events"]))
        return cls(h, a.stop, a.trace())

    def suffix(self, count):
        h = self.history
        cursor = len(h.through(count).visual)
        return Observation(
            History(Folio(h.visual.cells[cursor:]), h.events[count:]), self.stop, self.trace[count:]
        )

    def compare(self, other):
        physical = self.physical == other.physical
        return dict(physical=physical, exact=physical and self.details == other.details)

    def same_first(self, other):
        def first(x):
            if not x.history.events:
                return (x.stop, x.details[:1])
            return (x.history.through(1), x.details[:1])

        return first(self) == first(other)


def persist(h, path):
    path.mkdir(parents=True)
    files = h.files()
    for name, body in files.items():
        (path / name).write_bytes(body)
    assert History.load(path) == h
    return {k: sha(path / k) for k in files}


class Probe:
    """Copy the original head input and output. Never change its result."""

    def __init__(self):
        self.hidden = []
        self.outputs = []
        self.tags = []

    def __call__(self, mod, args, out):
        h = args[0]
        assert h.shape == out.shape == (1, 1, 256)
        self.hidden.append(h.reshape(-1).detach().clone())
        self.outputs.append((out.reshape(-1).detach() * 255).round().byte())

    def annotate(self, obs):
        stamps = iter(stamp_positions(obs.history.events))
        for i, event in enumerate(obs.trace):
            draw = event["verb"] == native.pen.DRAW
            if draw:
                b = bytes(self.outputs[len(self.tags)].numpy())
                assert b == native.read_bytes(obs.history.visual.cells[next(stamps)])
            self.tags.append((draw, i))
        assert len(self.tags) == len(self.outputs)

    def store(self, path):
        payload = dict(
            hidden=torch.stack(self.hidden),
            pictures=torch.stack(self.outputs),
            decisions=torch.tensor(self.tags, dtype=torch.int32),
        )
        save_file(payload, str(path))
        return dict(n=len(self.tags), draws=sum(d for d, _ in self.tags), file=sha(path))


def run(pipe, q, prior=None, cache=True, probe=None):
    handle = None
    if probe is not None:
        handle = pipe.writer.writer.model.paint.register_forward_hook(probe)
    try:
        start = perf_counter()
        result = pipe.write(
            q,
            history=prior,
            maximum=LENGTH - (len(prior.events) if prior else 0),
            pictures_only=True,
            cache=cache,
        )
        delay = perf_counter() - start
    finally:
        if handle is not None:
            handle.remove()
    r = result.reply
    assert not any(x is not None for x in r.projection.cells)
    obs = Observation(History.from_reply(r), r.stop, r.trace["events"], delay)
    if probe is not None:
        probe.annotate(obs)
    return obs


def command(arm, pin, question, saved, expected, target):
    cmd = [
        sys.executable,
        "-m",
        "equisymbol.continue_ink",
        "--writer",
        arm,
        "--question-ink",
        str(question),
        "--history",
        str(saved),
        "--pictures-only",
        "--maximum",
        str(LENGTH - len(History.load(saved).events)),
        "--output",
        str(target),
    ]
    if arm != "address":
        cmd += ["--release", pin]
    start = perf_counter()
    data = subprocess.run(cmd, capture_output=True, check=True)
    wall = perf_counter() - start
    info = json.loads(data.stdout)
    expected_files = info["files"]
    assert all(sha(target / k) == v for k, v in expected_files.items())
    merged = History.load(target)
    initial = History.load(saved)
    cells = merged.visual.cells[len(initial.visual) :]
    e = merged.events[len(initial.events) :]
    prior = merged.through(len(initial.events))
    want = expected.history
    assert prior == initial and info["pictures_only"] and "readings" not in info["suffix"]
    suffix = Folio(cells)
    assert info["suffix"]["fingerprint"] == suffix.fingerprint
    assert info["suffix"]["boundaries"] == History(suffix, e).boundaries
    if cells:
        assert unpack((target / "answer.html").read_bytes()) == suffix
    return dict(
        wall=wall,
        correct=History(suffix, e) == want and expected.stop == info["stop"],
        report=hashlib.sha256(data.stdout).hexdigest(),
        files=expected_files,
    )


def item(pipe, arm, pin, root, q, info, row, bank, probe):
    folder = root / q["id"]
    folder.mkdir()
    page = emit.external.page(q).page
    folio = Folio(tuple(g for g in page.positions if isinstance(g, Glyph)))
    assert native.Page.query(folio) == page
    sheet_file = folder / "source.html"
    sheet_file.write_bytes(sheet(folio))
    assert unpack(sheet_file.read_bytes()) == folio
    # Instrument only the first pass over each public input.
    baseline = run(pipe, folio, probe=probe)
    old = Observation.gpu(q, row)
    h = baseline.history
    n = min(THROUGH, len(h.events))
    p = h.through(n)
    path = folder / "events"
    files = persist(p, path)
    reentered = History.load(path)
    expected = baseline.suffix(n)
    second = run(pipe, folio, prior=reentered)
    full = run(pipe, folio, cache=False)
    stats = dict(
        nonempty=bool(n),
        visible=bool(len(p.visual)),
        events=n,
        prior=len(p.visual),
        cross_device=baseline.compare(old),
        reentry=second.compare(expected),
        uncached=full.compare(baseline),
        elapsed=dict(first=baseline.seconds, uncached=full.seconds, resumed=second.seconds),
    )
    private = dict(
        id=q["id"],
        **info,
        source=sha(sheet_file),
        prefix=files,
        baseline=baseline.log(folder / "baseline"),
        gpu=old.log(folder / "gpu"),
        suffix=second.log(folder / "suffix"),
        uncached=full.log(folder / "uncached"),
    )
    changed, meta = swap_last(p, bank)
    if changed is not None:
        private["intervention"] = persist(changed, folder / "edited")
        edit = run(pipe, folio, prior=changed)
        private["response"] = edit.log(folder / "edited-reply")
        stats["edit"] = dict(
            **meta,
            seconds=edit.seconds,
            next_changed=not edit.same_first(second),
            suffix_changed=not edit.compare(second)["exact"],
            pictures_changed=edit.history.visual != second.history.visual,
        )
    else:
        stats["edit"] = None
    # The reserved token view uses two role controls either side of the prompt.
    # Those belong to the assistant, not to the question's visible content.
    if info["index"] == 0:
        pieces = Pieces.native(q["tokens"][2:-2])
        assert pieces.text == q["prompt"]
        text = pipe.prepare(q["prompt"]).working.visual
        tokens = pipe.prepare(pieces).working.visual
        stats["text"] = text == folio
        stats["tokens"] = tokens == folio
        r = command(arm, pin, sheet_file, path, second, folder / "fresh")
        private["command"] = r
        stats.update(fresh=r["correct"], cold=r["wall"])
    private["outcomes"] = stats
    return private


def aggregate(records):
    import statistics

    def time(values):
        return dict(raw=values, median=statistics.median(values), total=sum(values)) if values else None

    t = [x["outcomes"] for x in records]
    fresh = [x for x in t if "fresh" in x]
    edit = [x["edit"] for x in t if x["edit"] is not None]
    a = {
        k: {v: sum(x[k][v] for x in t) for v in ("physical", "exact")}
        for k in ("cross_device", "reentry", "uncached")
    }
    return dict(
        total=len(t),
        nonempty=sum(x["nonempty"] for x in t),
        visible=sum(x["visible"] for x in t),
        **a,
        group_counts=dict(Counter(x["events"] for x in t)),
        edit=dict(
            n=len(edit),
            **{
                k: sum(x[k] for x in edit)
                for k in ("in_bank", "next_changed", "suffix_changed", "pictures_changed")
            },
        ),
        command=dict(n=len(fresh), **{k: sum(x[k] for x in fresh) for k in ("text", "tokens", "fresh")}),
        passed=a["reentry"]["exact"] == len(t) == 32
        and len(fresh) == 4
        and all(x["text"] and x["tokens"] and x["fresh"] for x in fresh),
        seconds=dict(
            **{k: time([x["elapsed"][k] for x in t]) for k in ("first", "uncached", "resumed")},
            edit=time([x["seconds"] for x in edit]),
            cold=time([x["cold"] for x in fresh]),
        ),
    )


def main(freeze, arm):
    start = perf_counter()
    cg = src.bounds(8, False)
    assert sha(PUBLIC / "protocol.md") == RULE and sha(PUBLIC / "search.md") == SEARCH
    assert arm in emit.VISUAL
    out = PUBLIC / (arm + ".json")
    work = LOCAL / arm
    if work.exists() or out.exists():
        raise FileExistsError("Preserve first replay")
    roster, releases = emit.check(TASK, freeze)
    questions = roster[TASK]
    cases = selection(questions)
    release = releases[arm]
    pin = release["release"]
    observed = load_rows(emit.raw(TASK, arm, TASK), release["outputs"][TASK]["file"])
    t0 = perf_counter()
    pen, parameters = emit.restore(arm, pin, "cpu")
    pipe = Continuation(pen)
    loaded = perf_counter() - t0
    cat = arm in CATEGORICAL
    raw = pen.writer.model.paint.bank if cat else pen.ink
    assert raw.dtype == torch.uint8
    bank = {bytes(x) for x in raw.reshape(-1, 256).numpy()}
    probe = Probe() if cat else None
    records = []
    work.mkdir(parents=True)
    for q, row in zip(questions, observed, strict=True):
        assert q["id"] == row["id"]
        if q["id"] not in cases:
            continue
        records.append(item(pipe, arm, pin, work, q, cases[q["id"]], row, bank, probe))
        if len(records) % 8 == 0:
            print("replayed", arm, len(records), round(perf_counter() - start, 3), flush=True)
    assert len(records) == 32 and [x["id"] for x in records] == list(cases)
    inputs = probe.store(work / "inputs.safetensors") if cat else None
    assert not cat or not set(vars(pen)).intersection(("exact", "readout"))
    file = save_rows(work / "replies.jsonl.gz", records)
    assert list(load_rows(work / "replies.jsonl.gz", file)) == records
    costs = src.receipt(cg, start)
    assert costs["seconds"] < 5400 and not costs["swap_bytes"]
    results = aggregate(records)
    write(
        out,
        dict(
            arm=arm,
            freeze=freeze,
            selection=src.PANEL,
            release=pin,
            model=release["model"],
            parameters=parameters,
            pictures=len(bank),
            procedure=RULE,
            search=SEARCH,
            code={k: sha(k) for k in MODULES},
            ledger=file,
            inputs=inputs,
            summary=results,
            restore=loaded,
            cost=costs,
        ),
    )
    print("terminal", sha(out), results["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
