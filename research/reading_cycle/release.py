"""Restore the four terminal states without opening a marker of correctness."""

from research.candidate_feedback import study as dev
from research.united_reading import release as prev
from equisymbol.united import Reader
from . import study as a
from .study import s, b, c, u

DEV = "5030a87b5614568c5099bf0eee5f13a9fbc28f1c528d3d596fdd1caf5f1df3ba"
VIEWS = {
    "normal": "none",
    "reverse": "none",
    "no_question": "question",
    "no_passage": "passage",
}


def code():
    return [
        *prev.code(),
        a.R / "release.py",
        dev.R / "study.py",
        dev.path("roster"),
        a.path("roster"),
        a.path("course"),
        a.path("pilot"),
        a.path("teacher"),
        a.A / "plan.md",
        a.A / "proof.json",
        *(a.path(k) for k in a.STUDENTS),
    ]


def fits(pins):
    assert len(pins) == len(a.STUDENTS)
    result = {k: a.read(k, h) for k, h in zip(a.STUDENTS, pins, strict=True)}
    ref = result["labels"]
    for v in result.values():
        for k in (
            "teacher",
            "prior",
            "initial",
            "logic",
            "covered",
            "seed",
            "sizes",
            "steps",
            "order",
            "grouping",
            "schedule",
            "random_final",
            "mask_stream",
            "learning_rate",
            "dropout",
            "total",
            "trainable",
            "observed",
            "padded_work",
            "replayed",
        ):
            assert v[k] == ref[k], k
    assert (
        ref["distilled"] == 0
        and ref["seed"] == a.SEED
        and ref["learning_rate"] == 0.00001
    )
    assert (
        result["mean"]["distilled"]
        == result["cycle"]["distilled"]
        == 3 * ref["covered"]
    )
    parent = u.read("transfer", ref["prior"])
    assert (
        parent["final"] == ref["initial"]
        and ref["total"] == parent["total"] == 85836590
    )
    out = dict(transfer=parent, **result)
    assert len({r["final"] for r in out.values()}) == 4
    return out


def restore(spec):
    eye = b.optical()["state"]
    out = {}
    for arm, row in spec.items():
        loc = u.W if arm == "transfer" else a.W
        out[arm] = Reader.restore(
            s.EYE, eye, loc / (arm + ".safetensors"), row["state"], "cuda"
        )
    return out


def partition(keys):
    sites = a.read("teacher", keys["labels"]["teacher"])
    roster = sites["roster"]
    assert sites["covered"] >= 4096
    meta, option = prev.photos()
    return dict(logic=roster, dev=DEV, option=option), meta


def panels(sources):
    assert sources["dev"] == DEV
    branch = prev.release.questions(sources["option"])
    data = dev.read("roster", DEV)
    devset = [
        r
        for r in c.consume(dev.W / "questions.gz", data["files"]["questions.gz"])
        if r["genre"] == "logic"
    ]
    table = a.read("roster", sources["logic"])
    inputs = list(c.consume(a.W / "test.gz", table["files"]["test.gz"]))
    pilot = [
        {k: v for k, v in r.items() if k != "index"}
        for j, r in enumerate(c.consume(a.W / "train.gz", table["files"]["train.gz"]))
        if j < 256
    ]
    assert (len(branch), len(devset), len(inputs), len(pilot)) == (
        1819,
        1569,
        table["testing"],
        256,
    )
    for category, rows in [
        ("option", branch),
        ("train", pilot),
        ("dev", devset),
        ("test", inputs),
    ]:
        assert all("index" not in r and "answer" not in r for r in rows)
        for row in rows:
            for face in (0, 1):
                yield category, row, face


def count(testing):
    return 1100 * 4 + 2 * 4 * (1819 + 1569 + 256 + 4 * testing)


def requested(section):
    return list(VIEWS) if section == "test" else ["normal"]
