"""Only photographed sources and the same stripped question projection at every reader."""

from research.paper_on_desk import study as ps, inputs, practice
from equisymbol import line_alphabet
from . import study as s
from .study import c

RESERVE = "b11302dafbb57f45d515875359d439ba25150b4e657871c020d712490b7b21a6"
OLD = "8bb6610a7249638968bbc97852ddbd4081c97cc600eda665252770e61a8dcd14"
OLD_SEAL = "89aeb8beecec899bce22dd4bb35d40f3bb359aca6d00b97f7a5c92fbc08f5eff"
ARMS = ("region", "lines", "predict")


def sources():
    return [
        *practice.sources(),
        s.R / "sources.py",
        ps.R / "study.py",
        ps.R / "inputs.py",
        *[
            "equisymbol/" + k + ".py"
            for k in ("line_encoder", "line_alphabet", "line_capture", "printed_paper")
        ],
        c.check(ps.path("reserve"), inputs.RESERVE),
        c.check(ps.path("downloads"), s.ORDER),
        c.check(ps.path("read"), OLD),
        c.check(ps.path("seal"), OLD_SEAL),
        c.check(s.path("reserve"), RESERVE),
        inputs.prompt_file(),
    ]


def records(download, group):
    if group == "earlier":
        yield from inputs.records(s.ORDER)
        return
    assert group == "new"
    doc = s.read("downloads", download)
    reservation = s.read("reserve", RESERVE)
    assert doc["bindings"][str(s.path("reserve"))] == RESERVE
    qs = {
        r["id"]: r["questions"] for r in c.consume(inputs.prompt_file(), inputs.PROMPTS)
    }
    assert len(qs) == 281
    for ordinal, record, call in zip(
        range(44, 88), reservation["cases"], doc["calls"], strict=True
    ):
        k = record["id"]
        assert (
            k == call["id"] == c.digest(record["arxiv"])
            and ordinal == record["ordinal"]
        )
        prompts = qs[k]
        assert all(set(r) == {"key", "body", "at"} for r in prompts)
        assert [r["key"] for r in prompts] == record["questions"]
        path = None
        if call["file"]:
            assert call["file"] == record["arxiv"] + ".pdf"
            path = s.file(doc, call["file"])
        yield record, path, prompts


def assets(check, arm):
    assert arm in ("lines", "predict")
    review = s.read("fit-check", check)
    assert review["verified"] and review["releases"][arm]["verified"]
    run = s.read(arm, review["camera" if arm == "predict" else "other"])
    name = arm + ".safetensors"
    assert (
        run["state"] == review["releases"][arm]["state"]
        and run["alphabet"] == line_alphabet.alphabet_sha()
    )
    return s.file(run, name), run["files"][name]


def freeze_name(arm, group):
    assert (
        arm in ARMS
        and group in ("earlier", "new")
        and not (arm == "region" and group == "earlier")
    )
    return arm + "-" + group


def stage(arm, group):
    v = freeze_name(arm, group)
    return v, v + ".jsonl.gz", v + ".zip"
