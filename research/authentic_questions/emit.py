"""Write before opening either scoring key. Use the original partition for both alphabets."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import torch
from safetensors.torch import load_file
from research.answer_runs import course, emit, camera
from research.full_script import responses as original, study as wide
from research.phrase_ink import learn
from equisymbol.answer_runs import decoder
from equisymbol.full_script import alphabet, model
from . import study as s, fit
from .study import previous as old, c

OUTPUT = "output.jsonl.gz"
PACKETS = "output.zip"
CODE = [
    *fit.CODE,
    wide.R / "responses.py",
    wide.R / "study.py",
    s.R / "camera.py",
    s.R / "emit.py",
]


def next_inputs(cam, narrow, full):
    with ZipFile(s.file(cam, camera.INK)) as z:

        def read(key):
            blob = z.read(key + ".eqr")
            assert c.digest(blob) == key
            return blob

        for i, v in enumerate(s.rows(cam, camera.SOURCES)):
            assert v["index"] == i
            if v["page"] is None or v["question"] is None:
                x = v, None, None
                yield x, x, False
                continue
            page = read(v["page"])
            q = read(v["question"])

            def one(tape):
                return v, tape.example(tape.observed(page), tape.observed(q)), page

            base, extra = one(narrow), one(full)
            changed = False
            for key in ("page", "question"):
                b = getattr(base[1], key)
                a = getattr(extra[1], key)
                assert alphabet.confirm(b, a, len(narrow.ink.names))
                changed |= alphabet.changed(a, narrow)
            yield base, extra, changed


def panels(cam, narrow, full):
    prior = old.read("camera", s.CAMERA)
    return dict(
        second=list(next_inputs(cam, narrow, full)),
        repeated=list(original.inputs(prior, narrow, full)),
    )


def masked(samples):
    """Only the register used to display the answer determines eligibility."""
    small = [v[0] for v in samples]
    # Retain the original batch on the old comparison. Use the same batching rule
    # for the second panel, with the narrow input width as the common key.
    groups = list(emit.groups(small))
    for group in groups:
        for flag in (False, True):
            if not any(samples[i][-1] == flag for i in group):
                continue
            members = [i for i in group if samples[i][int(flag)][1].within]
            assert set(
                i
                for i in group
                if samples[i][-1] == flag and samples[i][int(flag)][1].within
            ) <= set(members)
            if members:
                yield flag, members


def decisions(sets):
    for key, pool in sets.items():
        for i, ((r, p, _), (_, w, _), changed) in enumerate(pool):
            assert r["index"] == i
            q = w if changed else p
            omitted = "input" if not p else "width" if not q.within else None
            if p and not p.within:
                assert not w.within
            yield dict(
                panel=key,
                index=i,
                extended=changed,
                page=r["page"],
                question=r["question"],
                missing=omitted,
                arms={},
            )


def arms_for(name):
    return ("parent", "candidate") if name == "second" else ("candidate",)


@torch.no_grad()
def main(pin, photo, earlier):
    t, b = s.begin(
        "outputs",
        *CODE,
        c.check(s.path("fit"), pin),
        c.check(s.path("camera"), photo),
        c.check(wide.path("score"), earlier),
        gpu=True,
    )
    trained = s.read("fit", pin)
    cam = s.read("camera", photo)
    assert cam["course"] == trained["course"] and trained["previous"] == s.RESTORE
    record = wide.read("score", earlier)
    base = wide.read("responses", record["responses"])
    small = course.tapes()
    full = alphabet.expand(small)
    assert base["camera"] == s.CAMERA and base["alphabet"] == alphabet.manifest(
        small, full
    )
    sets = panels(cam, small, full)
    assert (
        len(sets["repeated"]) == 1910 and len(sets["second"]) == cam["counts"]["cases"]
    )
    out = list(decisions(sets))
    lookup = {(v["panel"], v["index"]): v for v in out}
    assert len(lookup) == len(out)
    groups = {k: list(masked(v)) for k, v in sets.items()}
    print("inputs", len(out), {k: len(v) for k, v in groups.items()}, flush=True)
    seen = set()
    timing = {}
    board = old.earlier.energy.energy()
    start = perf_counter()
    net = fit.init(small.abc)
    net.eval()
    extra = model.Extension.install(small, full, net)
    pens = [decoder.Writer(small, net), decoder.Writer(full, extra)]
    torch.cuda.synchronize()
    elapsed = perf_counter() - start

    def store(fp):
        with ZipFile(fp, "w") as z:

            def save(blob):
                key = c.digest(blob)
                if key not in seen:
                    z.writestr(ZipInfo(key + ".eqr"), blob)
                    seen.add(key)
                return key

            for label in ("parent", "candidate"):
                if label == "candidate":
                    net.load_delta(
                        load_file(str(s.file(trained, learn.WEIGHTS)), device="cpu")
                    )
                expected = trained["terminal" if label == "candidate" else "initial"]
                assert learn.signature(net) == expected
                for name, pool in sets.items():
                    if label not in arms_for(name):
                        continue
                    clock = perf_counter()
                    stats = Counter()
                    for j, (flag, g) in enumerate(groups[name]):
                        use = int(flag)
                        frames = emit.interval(
                            full if flag else small, [pool[i][use] for i in g]
                        )
                        reply = pens[use].batch(frames, "page")
                        stats["computed"] += len(reply)
                        for i, a in zip(g, reply, strict=True):
                            row = lookup[name, i]
                            if flag == row["extended"]:
                                assert not row["missing"] and label not in row["arms"]
                                row["arms"][label] = next(
                                    emit.collect([a], save, stats)
                                )
                        if (j + 1) % 24 == 0:
                            print(
                                name,
                                label,
                                j + 1,
                                len(groups[name]),
                                stats["issued"],
                                round(perf_counter() - clock, 1),
                                flush=True,
                            )
                    torch.cuda.synchronize()
                    timing[name + "_" + label] = dict(
                        seconds=perf_counter() - clock, **stats
                    )
                assert learn.signature(net) == expected

    files = {PACKETS: c.install(s.W / PACKETS, store)}
    for v in out:
        assert tuple(v["arms"]) == (() if v["missing"] else arms_for(v["panel"]))
    files[OUTPUT] = c.rows(s.W / OUTPUT, out)
    print("done", timing, flush=True)
    s.finish(
        "outputs",
        t,
        b,
        board=board,
        fit=pin,
        camera=photo,
        earlier=earlier,
        files=files,
        weights=trained["terminal"],
        load_s=elapsed,
        inputs=len(out),
        runs=timing,
        register=base["alphabet"],
        unique=len(seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
