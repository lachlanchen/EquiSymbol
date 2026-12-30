"""Record decisions, glyph observations and original outputs before opening any labels."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from equisymbol import conditional_reader as u
from research.shared_turns import emit as previous
from . import study as s, pack
from .study import c

a = previous.prior
ARMS = ("full", "packed")
ORIGINAL = ("clean", "coqa")
MODES = (*ORIGINAL, "jpeg", "substitute", "archive")
CHECKS = ("displaced", "joint", "motion")
CODE = s.E / "conditional_reader.py"
ROSTER = "2c7050b2c0f7ae9add9d12dd6d9e13479ff62ad42a0741c5c2919271cb2a988d"
PRE = "7975755a5a334b0e1b7200b4e8b102f92fbd8d8150f80385d2e06af109e3ea41"
FITS = (
    "26f32128af64ad3ebf42e2e6dc742b93a7874bff87c7f81096ef3596a1d4a006",
    "7cdca2a661de89f7fd0ac62362e967a4c25abd8341816a1bf9881e151682bb69",
)


def plans(arm):
    for view in MODES:
        yield "input", view
    for policy in CHECKS if arm == "full" else CHECKS[:1]:
        for view in ORIGINAL:
            yield policy, view


def contents(pin, arm):
    d = s.read("pack", pin)
    projection = s.read("fit", d["fit"])
    weights, pr = pack.original()
    assert (
        d["verified"]
        and projection["verified"]
        and d["weights"] == weights
        and pr == d["joint"]
    )
    cooked = arm == "packed"
    packed = s.file(d, pack.DATA)
    selector = s.file(projection, pack.fit.WEIGHTS)
    params = dict(
        condition=c.sha(selector),
        bank=weights["bank"],
        camera=weights["camera"],
        joint=weights["joint"],
        displacement=c.sha(packed) if cooked else None,
        full=None if cooked else weights["state"],
    )
    roster, other, paths = previous.materials(PRE, FITS)
    assert roster == ROSTER and other["shared"]["bank"] == weights["bank"]
    paths.update(c.pins([packed, selector, pack.BASE]))
    if not cooked:
        paths.update(c.pins([pack.FULL]))
    c.verify(paths)
    return params, paths


def dependencies():
    return [
        *previous.dependencies(),
        previous.s.R / "emit.py",
        s.R / "emit.py",
        s.R / "pack.py",
        s.R / "fit.py",
        pack.fit.project.CODE,
        CODE,
        s.E / "turn_reader.py",
        s.path("pack"),
        s.path("fit"),
    ]


def panel(view, scope):
    return view if view in previous.EXTRA else scope


def cycle(order):
    # Convert the global physical address back to the within-collection ordinal
    # before hashing. Use a single English permutation across both sources.
    by = defaultdict(list)
    count = Counter()
    for corpus, address in order:
        n = count[corpus]
        count[corpus] += 1
        key = c.digest(f"conditional/signal/{corpus}/{n}")
        by["zh" if corpus == "zh" else "en"].append((key, (corpus, address)))
    donors = {}
    for group in by.values():
        sorted_items = [k for _, k in sorted(group)]
        for index, left in enumerate(sorted_items):
            right = sorted_items[(index + 1) % len(group)]
            assert left != right and left not in donors
            donors[left] = right
    return donors


def position(values, turn):
    return values[min(turn, len(values) - 1)] if values else 0.0


def issue(session, q, selected, displaced):
    a.sync()
    start = perf_counter()
    try:
        obj = session.ask(q, forced=selected, displaced=displaced)
        source, display = obj.output.packets()
    except ValueError as e:
        session.reset()
        a.sync()
        return None, None, None, perf_counter() - start, "query/" + str(e)
    a.sync()
    return obj, source, display, perf_counter() - start, None


def records(net, view, policy, save, reference, profile):
    name = policy + "-" + view
    old = policy in u.CLASSES
    changed = policy == "displaced"
    donors = cycle(reference) if changed else {}
    total = Counter()
    times = []
    setup = []
    for row, (i, j, scope, linked, photo, questions) in enumerate(
        previous.cases(ROSTER, view)
    ):
        session, failure, begin = a.opened(net, view, photo)
        setup.append(begin)
        key = panel(view, scope), i
        if policy == "input" and view in ORIGINAL:
            assert key not in reference
            reference[key] = []
        donor = donors[key] if changed else None
        signals = reference[donor] if changed else None
        media = c.digest(photo) if photo is not None else None
        n = session.page.n if session is not None else None
        matrix = None
        for k, q in enumerate(questions):
            err = failure
            elapsed = 0.0
            fields = {}
            activation = 0.0
            if session is not None:
                if not linked:
                    session.reset()
                req = position(signals, k) if changed else None
                output, r, w, elapsed, err = issue(
                    session, q, policy if old else None, req
                )
                if output is not None:
                    st = output.step
                    activation = output.evidence
                    h = save(previous.originals(st, session))
                    assert matrix is None or matrix == h
                    matrix = h
                    fields = a.record(st, r, w, save)
                    fields.update(
                        optical=h,
                        route=output.route,
                        memory=output.memory,
                        reject=output.decline,
                        input=save(output.keys),
                        logit=activation,
                        applied=output.applied,
                        cumulative=output.choice.total,
                    )
                    for label in ("reject", "memory", "history"):
                        total[label] += int(bool(fields[label]))
                    total[output.route] += 1
                    total[fields["kind"]] += 1
            if policy == "input" and view in ORIGINAL:
                reference[key].append(activation)
            if err is not None:
                total["failure"] += 1
            times.append(elapsed)
            yield dict(
                mode=view,
                policy=policy,
                i=i,
                source=j,
                scope=scope,
                turn=k,
                media=media,
                query=c.digest(q),
                n=n,
                capture=begin if k == 0 else 0.0,
                elapsed=elapsed,
                failure=err,
                donor=donor,
                **fields,
            )
        if (row + 1) % 50 == 0:
            print(
                name,
                row + 1,
                len(times),
                dict(total),
                round(sum(setup) + sum(times), 1),
                flush=True,
            )
    valid = [v for v in times if v]
    assert valid
    profile[name] = dict(
        pages=len(setup),
        questions=len(times),
        calls=len(valid),
        capture=sum(setup),
        turns=sum(times),
        total=sum(setup) + sum(times),
        counts=dict(total),
        median=float(np.median(valid)),
        p95=float(np.quantile(valid, 0.95)),
    )


def main(arm, pin):
    assert __debug__ and arm in ARMS
    name = "read-" + arm
    t, b = s.begin(name, *dependencies(), gpu=True)
    params, files = contents(pin, arm)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    board = s.energy.energy()
    start = perf_counter()
    net = u.Reader.restore(device="cuda:0", graphs=True, **params)
    a.sync()
    load = perf_counter() - start
    assert list(net.limits) == list(previous.cuts())
    warm = a.warmup(net)
    print("initialized", arm, round(load, 3), flush=True)
    profile = {}
    hashes = {}
    target = s.W / name
    assert not target.exists()
    reference = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / name
        root.mkdir()
        with ZipFile(root / "packets.zip", "x", allowZip64=True) as z:
            save = a.Payloads(z)
            for policy, view in plans(arm):
                filename = policy + "-" + view + ".gz"
                calls = records(net, view, policy, save, reference, profile)
                hashes[name + "/" + filename] = c.rows(root / filename, calls)
        hashes[name + "/packets.zip"] = c.sha(root / "packets.zip")
        size = sum(p.stat().st_size for p in root.iterdir())
        assert sum(p.stat().st_size for p in s.W.rglob("*") if p.is_file()) < 20 << 30
        root.rename(target)
    a.sync()
    s.finish(
        name,
        t,
        b | files,
        board=board,
        arm=arm,
        pack=pin,
        parameters=params,
        roster=ROSTER,
        cuts=list(net.limits),
        load=load,
        graphs=[len(m.system.attention.buffers) for m in (net.joint, net.motion)],
        first=warm,
        files=hashes,
        profile=profile,
        unique=len(save.seen),
        raw=save.size,
        bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
