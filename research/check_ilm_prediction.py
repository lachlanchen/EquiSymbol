"""Rebuild all legal support sets, wires and answers from the frozen files before grading."""

from collections import Counter
from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import sys
from research import emit_ilm_prediction as run, grade_stream_glance as prior
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

OUT = run.fit.PUB / "verified.json"
PROGRAM = ("research/check_ilm_prediction.py", *prior.BOUND)


def replay(pin):
    spec, rows = run.frozen(pin)
    arrived = set()
    sums = Counter()
    err = 0.0
    with ExitStack() as stack:
        images = stack.enter_context(ZipFile(run.DEST / "answers.zip"))
        scores = {k: stack.enter_context((run.DEST / (k + ".logits")).open("rb")) for k in run.NAMES}
        for index, (rec, (source, question, page)) in enumerate(
            zip(rows, run.prior.requests(), strict=True), 1
        ):
            assert all(source[k] == rec[k] for k in source)
            assert question.fingerprint == rec["q_pixels"] and page.fingerprint == rec["p_pixels"]
            assert tuple(rec["arms"]) == tuple(rec["scores"]) == run.NAMES
            for name, ans in rec["arms"].items():
                assert ans["arm"] == name
                n, tied, maximum = prior.check(images, page, ans, scores, rec)
                err = max(err, maximum)
                arrived.add(ans["rgba"])
                sums.update(legal=n, returns=1, top_ties=int(tied > 1))
            if index % 500 == 0:
                print("checked", index, flush=True)
        assert all(f.read(1) == b"" for f in scores.values())
        assert (
            arrived == set(images.namelist())
            and len(arrived) == len(images.namelist()) == spec["distinct"]
        )
    assert index == spec["requests"] and all(sums[k] == n for k, n in spec["counts"].items())
    return dict(
        preflight=spec["previous"] if "previous" in spec else spec["bindings"]["previous"],
        predictions=pin,
        sources=index,
        pictures=len(arrived),
        maximum_probability_error=err,
        checks=sums,
    )


def bindings():
    return {p: sha(p) for p in PROGRAM}


def validate(pin, auth):
    if not auth or sha(OUT) != auth:
        raise ValueError("Require independent physical verification")
    info = read(OUT)
    assert info["predictions"] == pin and info["checks"]["returns"] == 101280
    assert info["code"] == bindings()
    return run.frozen(pin)


def check(pin):
    t = perf_counter()
    c = cpu()
    if not __debug__ or OUT.exists():
        raise FileExistsError(OUT)
    bound = bindings()
    answer = replay(pin)
    assert bound == bindings()
    write(OUT, dict(**answer, code=bound, cost=receipt(c, t)))
    print(sha(OUT), answer, flush=True)


if __name__ == "__main__":
    check(*sys.argv[1:])
