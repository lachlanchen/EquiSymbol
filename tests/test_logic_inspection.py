"""Check the trial boundary without opening any student or teacher."""

from pathlib import Path
import pytest
from equisymbol import logic


def verify_trial():
    table = {}
    for i, name in enumerate(logic.STUDENTS):
        table[name] = dict(
            initial="start",
            total=85836590,
            steps=14918,
            prior="parent",
            teacher="trained",
            state=str(i),
            schedule="shared",
            logic=23136,
        )
    table.update(
        recount=dict(
            result="scores", verified=True, matched=78000, teacher=dict(training=11671)
        ),
        result=dict(
            seal="sealed",
            sections=dict(
                test=dict(n=1389, models={k: dict(solved=2) for k in logic.STUDENTS})
            ),
            decision=dict(qualified=False, position=False),
        ),
        seal=dict(write="test", checked=78000),
        write=dict(responses=78000, pins=logic.STUDENTS),
        teacher=dict(covered=11671, course="course"),
        course=dict(images=23136, scan="eye"),
        transfer=dict(final="start"),
        scan=dict(state="bank"),
    )
    return table


def test_deployment_accepts_only_complete_comparison(monkeypatch):
    table = verify_trial()
    monkeypatch.setattr(logic, "verified", lambda folder, key, sha: table[key])
    for i, name in enumerate(logic.STUDENTS):
        data, eye, f = logic.endpoints(name, "weights")
        assert eye.name == "eye.safetensors" and f == Path("weights/reading-cycle") / (
            name + ".safetensors"
        )
        assert data["reader"] == str(i) and data["name"].endswith(name.title())
        assert not data["qualified"] and data["primary"] == (name == "cycle")
    table["cycle"]["schedule"] = "another"
    with pytest.raises(ValueError):
        logic.endpoints("labels")
    table["cycle"]["schedule"] = "shared"
    table["seal"]["checked"] -= 1
    with pytest.raises(ValueError):
        logic.endpoints("cycle")


def test_refuse_missing_pin_and_unapproved_state(monkeypatch):
    with pytest.raises(ValueError, match="--study"):
        logic.restore()
    with pytest.raises(ValueError, match="Choose"):
        logic.endpoints("first-mean")
    monkeypatch.setattr(logic, "AUDIT", None)
    with pytest.raises(ValueError, match="verified release"):
        logic.endpoints("mean")
    with pytest.raises(SystemExit):
        logic.main(["--study", "--student", "not-trained", "--check"])
    with pytest.raises(SystemExit):
        logic.main(["--study", "--execution", "direct", "--device", "cuda", "--serve"])
