"""Question-first reading through every frozen line model, before reference access."""

from collections import Counter
from copy import deepcopy
from time import perf_counter
import sys
from zipfile import ZipFile
import torch
from safetensors.torch import load_file
from equisymbol import leaf, glyph_measure as gm
from research.press_test import native
from research.reading_refocus import focus as f, write as prev
from . import study as s, train
from .study import c

PACK = "packets.zip"
LEDGER = "responses.gz"


def trained(pins):
    runs = {}
    for name, pin in zip(s.RUNS, pins, strict=True):
        d = s.read(name, pin)
        assert d["arm"] == name[:-1] and d["seed"] == s.SEEDS[int(name[-1]) - 1]
        assert (
            d["steps"] == s.STEPS
            and d["batch"] == s.BATCH
            and d["marks"] == s.STEPS * s.BATCH * s.SIZE
        )
        assert d["real"] == 1143254 and d["real"] + d["other"] == s.STEPS * s.BATCH
        assert (
            d["params"]["complete"] == 85836590 and d["params"]["trainable"] == 529005
        )
        assert d["comparison"] == (
            [] if name.startswith("point") else [pins[s.RUNS.index("point" + name[-1])]]
        )
        s.asset(d, name + ".safetensors")
        s.asset(d, "labels-" + str(d["seed"]) + ".npy")
        runs[name] = d
    assert len(set(r["trained"] for r in runs.values())) == len(s.RUNS)
    assert len(set(r["preflight"] for r in runs.values())) == 1
    for i in (1, 2):
        for k in train.VERIFY:
            origin = runs["point" + str(i)][k]
            assert all(runs[a + str(i)][k] == origin for a in ("density", "flow"))
    assert runs["point1"]["views"] != runs["point2"]["views"]
    older = s.old.read("focus1", s.BASE)
    s.old.asset(older, "focus1.safetensors")
    return dict(older=older, **runs)


def readers(desk, runs):
    model = desk.reader.model.optical.eye
    assert model is desk.adaptive.optical.eye
    initial = f.fingerprint(model)
    out = dict(original=gm.Optics(model, "point", initial))
    for arm, d in runs.items():
        assert d["initial"] == initial
        addr = (
            s.old.asset(d, "focus1.safetensors")
            if arm == "older"
            else s.asset(d, arm + ".safetensors")
        )
        eye = deepcopy(model)
        eye.load_state_dict(load_file(str(addr)))
        assert torch.equal(model.basis, eye.basis)
        assert f.fingerprint(eye) == d["trained"]
        how = "density" if arm.startswith(("density", "flow")) else "point"
        out[arm] = gm.Optics(eye.eval().requires_grad_(False), how, d["trained"])
    assert list(out) == s.ALL
    return out


def cycle(i):
    start = i % len(s.ALL)
    return s.ALL[start:] + s.ALL[:start]


def address(row, q, form, name):
    return dict(i=row["i"], panel=row["panel"], **prev.address(row, q, name, form))


def run(reader, desk, raw, row, q, form, name):
    label = address(row, q, form, name)
    assert c.digest(raw) == label["media"]
    torch.cuda.synchronize()
    start = perf_counter()
    try:
        value = reader.read(desk, raw, q["q"])
    except ValueError as exc:
        torch.cuda.synchronize()
        return dict(
            label,
            status="reject",
            stop="reject",
            error=str(exc),
            boxes=[],
            text=None,
            complete=False,
            source=[],
            interval=None,
            question_boxes=[],
            answer_boxes=[],
            seconds=perf_counter() - start,
            frame=0.0,
            delivery=None,
            model=None,
            hashes={},
            auto=None,
        ), {}
    elapsed = perf_counter() - start
    r = value.answer
    done = r.status == "complete"
    files = {"answer.eqg": r.eqg, "answer.png": r.png} if done else {}
    assert (
        elapsed >= value.frame + value.delivery + value.model
        and len(value.adaptive) == 2
    )
    return dict(
        label,
        status=r.status,
        stop=r.status,
        complete=done,
        source=r.passage,
        boxes=value.boxes,
        text=None,
        answer_boxes=r.places or [],
        interval=r.span,
        question_boxes=r.question,
        score=r.score,
        auto=value.adaptive,
        seconds=elapsed - value.frame,
        frame=value.frame,
        model=value.model,
        delivery=value.delivery,
        hashes={k: c.digest(v) for k, v in files.items()},
    ), files


def gather(desk, eyes, data, source):
    cache = set()
    rows = []
    counts = Counter()

    def write(fd):
        with ZipFile(s.asset(data, s.IMAGES)) as z, ZipFile(fd, "w") as out:
            i = 0
            for item in source:
                for question in item["questions"]:
                    for form in s.FORMS:
                        raw = s.cmrc.s.take(z, item["media"][form])
                        for name in cycle(i):
                            record, files = run(
                                eyes[name], desk, raw, item, question, form, name
                            )
                            native.emit(rows, out, cache, record, files)
                            counts[name, record["status"]] += 1
                        i += 1
                if item["i"] % 8 == 0:
                    print(item["i"] + 1, len(rows), len(cache), flush=True)

    files = {PACK: c.install(s.W / PACK, write), LEDGER: c.rows(s.W / LEDGER, rows)}
    assert len(rows) == len(source) * 2 * len(s.FORMS) * len(s.ALL)
    return dict(
        files=files,
        calls=len(rows),
        entries=len(cache),
        statuses={k: {a: v for (x, a), v in counts.items() if x == k} for k in s.ALL},
    )


@torch.inference_mode()
def main(*pins):
    t, b = s.begin(
        "write",
        s.R / "write.py",
        s.R / "train.py",
        s.R / "preflight.py",
        s.old.R / "write.py",
        s.path("preflight"),
        s.path("reservation"),
        s.PROGRAM,
        *prev.SOURCE,
        *native.CODE,
        s.cmrc.s.R / "native.py",
        *[s.path(name) for name in s.RUNS],
        gpu=True,
    )
    states = trained(pins)
    pre = s.read("preflight", states["point1"]["preflight"])
    data, source = s.sources(pre["reservation"])
    assert not torch.cuda.is_initialized()
    f.setup(612333)
    first = s.old.old.energy()
    tic = perf_counter()
    desk = leaf.restore("cuda", study=True)
    torch.cuda.synchronize()
    load = perf_counter() - tic
    size = torch.cuda.memory_allocated()
    eyes = readers(desk, states)
    resident = torch.cuda.memory_allocated()
    start = perf_counter()
    prompt = "大学在哪里？"
    picture = leaf.png(leaf.surface("北京大学位于北京。", True).picture)
    for reader in eyes.values():
        reader.read(desk, picture, prompt)
    torch.cuda.synchronize()
    warm = perf_counter() - start
    detail = gather(desk, eyes, data, source)
    assert all(f.fingerprint(reader.eye) == reader.stamp for reader in eyes.values())
    assert desk.reader.model.optical.eye is eyes["original"].eye
    board = s.old.board(first)
    s.finish(
        "write",
        t,
        b,
        models=dict(zip(s.RUNS, pins, strict=True)),
        base=s.BASE,
        reservation=pre["reservation"],
        articles=len(source),
        board=board,
        load=load,
        base_bytes=size,
        reader=desk.stamp,
        prime_s=warm,
        all_bytes=resident,
        **detail,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
