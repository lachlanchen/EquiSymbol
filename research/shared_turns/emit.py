"""One complete deployment run. The original reply bank and locations are preserved."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from equisymbol import shared_turns as u
from research.reading_reflow import study as reflow
from research.turn_memory import emit as prior
from . import learning, roster, study as s
from .study import c

POLICIES = ("joint", *s.ARMS)
MODES = ("clean", "jpeg", "substitute", "alone")
EXTRA = ("coqa", "archive")


def modes(arm):
    if arm == "joint":
        return MODES[:3]
    if arm not in s.ARMS:
        raise ValueError("Unknown policy")
    return (*MODES, *EXTRA)


def dependencies():
    return [
        *learning.dependencies(),
        s.R / "emit.py",
        s.path("preflight"),
        s.path("roster"),
        *[s.path(a) for a in s.ARMS],
        *prior.old.inputs(),
        prior.s.R / "emit.py",
        prior.s.R / "study.py",
        prior.ARCHIVE,
        prior.census.d.PUBLIC,
        reflow.path("region"),
        reflow.R / "study.py",
    ]


def materials(pin, pins):
    pre = s.read("preflight", pin)
    course = s.read("course", pre["course"])
    assert pre["verified"] and course["verified"]
    sources = s.read("roster", course["roster"])
    assert sources["verified"]
    for k in sources["files"]:
        s.file(sources, k)
    camera = reflow.read("region", prior.CAMERA)
    reflow.file(camera, "region.safetensors")
    items = prior.s.read("course", course["voices"])
    assert items["verified"]
    compat = prior.s.read("census", s.CENSUS)
    files = {
        prior.s.file(compat, k): compat["files"][k]
        for k in (prior.census.SOURCE, prior.census.MEDIA)
    }
    refs = dict(joint={})
    for j, (arm, h) in enumerate(zip(s.ARMS, pins, strict=True)):
        m = s.read(arm, h)
        assert (
            m["preflight"] == pin and m["previous"] == list(pins[:j]) and m["verified"]
        )
        assert (
            m["plan"] == pre["plan"]
            and m["parameters"] == pre["parameters"]
            and m["initial"] == pre["initial"]
        )
        key = arm + ".safetensors"
        files[s.file(m, key)] = m["files"][key]
        refs[arm] = dict(arm=arm, state=m["files"][key])
    bank = [entry["sha256"] for entry in items["bank"]]
    assert bank[u.UNKNOWN] == course["variant"]
    for doc in refs.values():
        doc.update(bank=bank, joint=s.PIN, camera=camera["final"])
    files.update({Path(k): h for k, h in items["files"].items() if k.endswith(".eqg")})
    files[reflow.W / "region.safetensors"] = camera["final"]
    files[prior.s.path("course")] = course["voices"]
    files[learning.l.ROOT / "release.json"] = s.PIN
    return course["roster"], refs, {str(k): v for k, v in files.items()}


def cases(pin, mode):
    if mode in EXTRA:
        for item, index, page, questions in prior.cases(
            "archive" if mode == "archive" else "clean"
        ):
            assert item["index"] == index
            yield index, index, item["domain"], True, page, questions
        return
    assert mode in MODES
    roster_doc = s.read("roster", pin)
    src = list(s.rows(roster_doc, roster.SOURCE))
    with ZipFile(s.file(roster_doc, roster.PICTURES)) as z:
        for i, row in enumerate(src):
            if mode == "alone" and row["lang"] != "en":
                continue
            j = row["donor"] if mode == "substitute" else i
            assert row["i"] == i and src[j]["i"] == j and row["lang"] == src[j]["lang"]
            v = "jpeg" if mode == "jpeg" else "clean"
            page = None
            if src[j]["images"]:
                page = z.read(f"{j}/{v}")
                assert c.digest(page) == src[j]["images"][v]
            yield (
                i,
                j,
                row["lang"],
                (row["lang"] == "en" and mode != "alone"),
                page,
                row["questions"],
            )


def capture(step, source, display, save):
    answer = step.output
    # The bank score already includes the lifted route. Preserve its
    # float64 value through the independent decision check.
    views = (
        step.views
        if step.probability is None
        else [
            [save(h.astype("<f8").tobytes()), save(x.astype("<f4").tobytes())]
            for h, x in step.views
        ]
    )
    return dict(
        kind="quote" if answer.word is None else "bank",
        word=answer.word,
        start=answer.left,
        stop=answer.right,
        boxes=answer.boxes,
        original=save(source.payload),
        display=save(display.payload),
        text=None if display.unidentified else "".join(display.characters),
        unreadable=len(display.unidentified),
        symbols=len(display.addresses),
        length=len(display.ink),
        question=step.question,
        context=step.combined,
        history=step.previous,
        ordinal=step.turns,
        probability=answer.probability,
        bank_mass=answer.bank_mass,
        views=views,
    )


def declined(model, step, cuts):
    if model.mode == "joint":
        result = u.t.ws.m.combine(step.observation.windows, step.question, step.views)
        return result.log_odds < cuts[result.language]
    return model.declined(step)


def originals(step, session):
    field = step.observation.original
    assert step.observation.photographed
    matrix = np.column_stack(
        (field.boxes, field.choices, np.zeros(session.page.n, dtype="i4"))
    ).astype("<i4")
    matrix[list(session.page.extra), 5] = 1
    return matrix.tobytes()


def streams(net, arm, roster_pin, mode, cuts, save, profile):
    log = Counter()
    clocks = []
    openings = []
    for idx, (i, j, scope, linked, photo, questions) in enumerate(
        cases(roster_pin, mode)
    ):
        session, error, start = prior.opened(net, mode, photo)
        openings.append(start)
        media = c.digest(photo) if photo is not None else None
        n = None if session is None else session.page.n
        visual = None
        for turn, q in enumerate(questions):
            failure = error
            elapsed = 0.0
            item = {}
            if session is not None:
                if not linked:
                    session.reset()
                step, a, b, elapsed, failure = prior.issue(session, q)
                if step is not None:
                    mark = perf_counter()
                    refuse = declined(net, step, cuts)
                    elapsed += perf_counter() - mark
                    item = capture(step, a, b, save)
                    code = save(originals(step, session))
                    assert visual is None or visual == code
                    visual = code
                    item.update(reject=refuse, optical=code)
                    if arm != "joint":
                        assert refuse == (
                            item["display"] == net.rejection_digest()
                            and item["kind"] == "bank"
                        )
            clocks.append(elapsed)
            if failure is None:
                log[item["kind"]] += 1
                log["reject"] += int(item["reject"])
                log["history"] += int(item["history"])
                log["unreadable"] += int(bool(item["unreadable"]))
            else:
                log["failure"] += 1
            yield dict(
                mode=mode,
                i=i,
                source=j,
                scope=scope,
                turn=turn,
                n=n,
                media=media,
                query=c.digest(q),
                capture=start if turn == 0 else 0.0,
                elapsed=elapsed,
                failure=failure,
                **item,
            )
        if not (idx + 1) % 50:
            print(
                arm,
                mode,
                idx + 1,
                len(clocks),
                dict(log),
                round(sum(openings) + sum(clocks), 1),
                flush=True,
            )
    times = [z for z in clocks if z]
    assert times
    profile[mode] = dict(
        pages=len(openings),
        questions=len(clocks),
        calls=len(times),
        counts=log,
        capture=sum(openings),
        turns=sum(clocks),
        total=sum(openings) + sum(clocks),
        median=float(np.median(times)),
        p95=float(np.quantile(times, 0.95)),
    )


def cuts():
    v = c.read(learning.l.ROOT / "release.json", s.PIN)
    return v["arms"]["joint"]["cuts"]


def main(arm, pin, *pins):
    assert __debug__ and arm in POLICIES
    name = "read-" + arm
    t, b = s.begin(name, *dependencies(), gpu=True)
    roster_pin, refs, add = materials(pin, pins)
    c.verify(add)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    board = s.energy.energy()
    limits = cuts()
    start = perf_counter()
    if arm == "joint":
        model = u.t.Reader.restore(
            arm="joint", state=None, root=s.W, device="cuda:0", graphs=True, **refs[arm]
        )
    else:
        model = u.Reader.restore(
            u.Release(**refs[arm]), root=s.W, device="cuda:0", graphs=True
        )
    prior.sync()
    restore = perf_counter() - start
    warm = prior.warmup(model)
    target = s.W / name
    assert not target.exists()
    profiles = {}
    files = {}
    print(arm, "load", restore, "first page", warm["capture"], flush=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / name
        root.mkdir()
        with ZipFile(root / "packets.zip", "x", allowZip64=True) as archive:
            save = prior.Payloads(archive)
            for mode in modes(arm):
                items = streams(model, arm, roster_pin, mode, limits, save, profiles)
                files[name + "/" + mode + ".gz"] = c.rows(root / (mode + ".gz"), items)
        files[name + "/packets.zip"] = c.sha(root / "packets.zip")
        size = sum(x.stat().st_size for x in root.iterdir())
        assert sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()) < 22 << 30
        root.rename(target)
    prior.sync()
    s.finish(
        name,
        t,
        b | add,
        board=board,
        arm=arm,
        preflight=pin,
        parents=list(pins),
        roster=roster_pin,
        weights=refs[arm],
        cuts=limits,
        load=restore,
        graphs=len(model.system.attention.buffers),
        first=warm,
        files=files,
        profile=profiles,
        unique=len(save.seen),
        raw=save.size,
        bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
