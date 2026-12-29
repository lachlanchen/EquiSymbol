"""Source-only serial reading from pixels or type. Store proposals even on a veto.

Record the full rank information for every view. The agreement and cost check
for earlier pages uses the same archive order and timing boundary as before.
"""

import sys
from collections import Counter
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from equisymbol import window_system as camera
from research.paired_support import write as old
from research.quote_or_silence import emit as prior

from . import pictures
from . import study as s
from .study import c

COMPARATORS = ("frozen", *s.ARMS, "general")
REFERENCE = "general"
TRIALS = ("new", "time", "full")


def inputs():
    return [
        s.R / "emit.py",
        s.path("pictures"),
        s.path("calibrate"),
        *pictures.paths(),
        *old.files(),
        *old.s.SOURCE_FILES,
        old.s.R / "write.py",
        old.s.R / "study.py",
        *(
            s.E / (k + ".py")
            for k in (
                "window_system",
                "window_reader",
                "paired_support",
                "reading_session",
                "page_flow",
                "uncertain_page",
                "alphabet_attention",
                "visual_cache",
                "visual_runs",
                "lines",
                "visual_features",
                "visual_moments",
                "sightline",
                "visual_dialogue/ink",
                "visual_dialogue/sightline",
                "visual_dialogue/layout",
            )
        ),
        "research/visual_dialogue/responses.py",
        "research/reading_field/fetch.py",
        c.check(old.s.W / old.s.PIN, s.SUPPORT),
    ]


def name(arm):
    assert arm in COMPARATORS
    return "observed-" + arm


def labels(arm):
    return TRIALS[:1] if arm in ("general", "frozen") else TRIALS


def files(arm, label):
    rel = arm + "-" + label
    return rel + ".gz", rel + ".zip"


def requests(book, arm, label):
    if label == "new":
        yield from pictures.sources(book, ("clean",) if arm == "general" else s.VIEWS)
    else:
        assert arm in s.ARMS and label in old.RUNS
        yield from old.requests(label)


def size(book, arm, label):
    if label != "new":
        return old.RUNS[label]
    return book["quantity"] * (1 if arm == "general" else len(s.VIEWS))


def parameters(arm, cal):
    if arm == "general":
        engine, meta = prior.install("general", None, None, torch.device("cuda:0"))
        return engine, meta
    kwargs = dict(device="cuda:0", capture=True)
    if arm == "frozen":
        net = camera.Reader.frozen(sha256=s.SUPPORT, **kwargs)
    else:
        net = camera.Reader.load(sha256=cal["files"]["release.json"], arm=arm, **kwargs)
    return net, dict(
        pin=net.pin, cuts=net.cuts, graphs=len(net.system.attention.buffers)
    )


@torch.inference_mode()
def native(net, paper, ask):
    try:
        view = camera.observe(net.system, ask, paper)
    except (ArithmeticError, ValueError) as error:
        return dict(failure="input/" + type(error).__name__, detail=str(error)), None
    result = net.select(view)
    reply = result.proposal
    shown = reply.spelling()
    output = dict(
        original=prior.serialize(reply.evidence), working=prior.serialize(reply.visual)
    )
    return dict(
        failure=None,
        n=len(view.original),
        q=len(view.question),
        picture=view.photographed,
        left=reply.left,
        right=reply.right,
        boxes=reply.boxes,
        spelling=shown.text,
        holes=list(shown.holes),
        probability=reply.probability,
        rank=result.score,
        threshold=result.cutoff,
        channel=result.language,
        best=result.view,
        rows=result.rows,
        released=result.accepted,
        probability_empty=result.probability_empty,
    ), output


def submit(arm, net, media, ask, language):
    if arm == "general":
        return prior.timed(arm, net, media, ask, language, None)
    torch.cuda.synchronize()
    start = perf_counter()
    result, output = native(net, media, ask)
    torch.cuda.synchronize()
    result["elapsed"] = perf_counter() - start
    return result, output


def warm(arm, net):
    q = old.q
    r = next(q.project.rows("train", c.read(q.sources.OUT, q.base.POP)))
    raw = q.encode(
        q.sources.printing.Print(r["language"]).print(r["passage"])[0], "clean"
    )
    a, b = submit(arm, net, raw, r["question"], r["language"])
    assert not a["failure"] and b is not None
    return dict(elapsed=a["elapsed"], id=r["id"], page=c.digest(raw))


def collect(arm, net, book, label):
    data, archive = files(arm, label)
    counter = Counter()
    seen = set()
    rows = []
    t = perf_counter()

    def visit(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for info, paper, question in requests(book, arm, label):
                result, output = submit(arm, net, paper, question, info["language"])
                prior.packet(
                    "general" if arm == "general" else "compact",
                    z,
                    seen,
                    paper,
                    result,
                    output,
                )
                assert not set(info) & set(result)
                rows.append(dict(info, **result))
                state = (
                    "failed"
                    if result["failure"]
                    else ("returned" if result.get("released", True) else "declined")
                )
                counter[
                    "/".join((info["kind"], info["language"], info["view"], state))
                ] += 1
                if len(rows) % (32 if arm == "general" else 1024) == 0:
                    print(
                        arm, label, len(rows), round(perf_counter() - t, 2), flush=True
                    )
            assert len(rows) == size(book, arm, label)

    packed = c.install(s.W / archive, visit)
    stored = {archive: packed, data: c.rows(s.W / data, rows)}
    stats = dict(
        n=len(rows),
        packets=len(seen),
        summary=counter,
        elapsed=sum(r["elapsed"] for r in rows),
    )
    print(label, stats, flush=True)
    return stats, stored


def main(pictures_sha, arm):
    stage = name(arm)
    t, b = s.begin(stage, *inputs(), gpu=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    book = s.read("pictures", pictures_sha)
    cal = s.read("calibrate", book["calibrate"])
    s.file(cal, "release.json")
    start = s.energy.energy()
    began = perf_counter()
    engine, meta = parameters(arm, cal)
    torch.cuda.synchronize()
    restore = perf_counter() - began
    initial = warm(arm, engine)
    batch = {}
    stored = {}
    for label in labels(arm):
        batch[label], paths = collect(arm, engine, book, label)
        stored.update(paths)
    s.finish(
        stage,
        t,
        b,
        board=start,
        pictures=pictures_sha,
        arm=arm,
        restore=restore,
        initial=initial,
        system=meta,
        batches=batch,
        files=stored,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
