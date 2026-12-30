"""Bind the empirically qualified state without copying any trained weights."""

from uuid import uuid4
import sys
from equisymbol import turn_reader
from . import grade, study as s
from .study import c
from research.turn_memory import study as earlier


def release(pin):
    t, bind = s.begin(
        "release",
        s.path("check"),
        s.path("result"),
        s.path("project"),
        s.path("seal"),
        s.R / "release.py",
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "project.py",
        s.R / "seal.py",
        s.INK,
        c.check(
            s.A / "application.md",
            "62c42dd66ffb16c0872894ef34a4de9dfcbb977edef27d3dad6f19833ab540ea",
        ),
    )
    review = s.read("check", pin)
    result = s.read("result", review["result"])
    assert review["verified"] and review["decision"] == result["decision"]
    assert result["decision"] == grade.decide(result["results"], result["comparisons"])
    arm = review["decision"]["preferred"]
    if arm not in s.TREATMENTS:
        raise ValueError("No qualified reader")
    projected, (sealed, docs) = grade.open_all(review["project"])
    assert projected["seal"] == review["seal"] == result["seal"]
    assert all(
        projected["checks"][arm + "/" + name]["packets"]
        == sealed["marking"][arm][name]["counts"]["committed"]
        for name in s.MEDIA
    )
    root = s.W / arm
    assert (
        s.W.resolve()
        == (earlier.W.parent / s.NAME).resolve()
        == (turn_reader.DEFAULT.parent / s.NAME).resolve()
    )
    path = root / turn_reader.MANIFEST
    obj = dict(
        format="EquiSymbol/TurnReader/1", arm="words", weights=docs[arm]["weights"]
    )
    fresh = path.with_name(".new-" + uuid4().hex)
    try:
        hashed = c.save(fresh, obj)
        if not path.exists():
            path.hardlink_to(fresh)
        assert c.read(path, hashed) == obj
    finally:
        fresh.unlink(missing_ok=True)
    reader = turn_reader.Reader.load(
        root=root, sha256=hashed, device="cpu", graphs=False
    )
    assert reader.mode == "words" and len(reader.words) == 8
    s.finish(
        "release",
        t,
        bind,
        task="cited",
        arm=arm,
        reader=hashed,
        verified=True,
        files={arm + "/" + path.name: hashed},
        read_weights=obj["weights"]["state"],
        check=pin,
    )


if __name__ == "__main__":
    assert __debug__
    release(sys.argv[1])
