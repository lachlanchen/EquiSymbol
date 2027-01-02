"""Check every emitted choice and its physical source before either reference join."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys
from research.answer_runs import verify, course
from equisymbol.full_script import alphabet
from . import study as s, emit
from .study import c, previous

CODE = [*emit.CODE, previous.R / "verify.py", s.R / "verify.py"]


def main(pin):
    t, b = s.begin("verification", *CODE, c.check(s.path("outputs"), pin))
    out = s.read("outputs", pin)
    cam = s.read("camera", out["camera"])
    narrow = course.tapes()
    full = alphabet.expand(narrow)
    assert alphabet.manifest(narrow, full) == out["register"]
    groups = emit.panels(cam, narrow, full)
    checked = defaultdict(Counter)
    seen = set()
    misses = Counter()
    populations = Counter()
    with ZipFile(s.file(out, emit.PACKETS)) as z:

        def payload(key):
            blob = z.read(key + ".eqr")
            assert key == c.digest(blob)
            seen.add(key)
            return blob

        expected = emit.decisions(groups)
        for req, v in zip(expected, s.rows(out, emit.OUTPUT), strict=True):
            assert req == dict(v, arms={})
            name = v["panel"]
            populations[name] += 1
            if v["missing"]:
                assert not v["arms"]
                misses[name + "_" + v["missing"]] += 1
                continue
            i = v["index"]
            arms = emit.arms_for(name)
            assert set(arms) == set(v["arms"])
            flag = v["extended"]
            site = groups[name][i][int(flag)]
            for k in arms:
                verify.check(
                    site,
                    payload,
                    v["arms"][k],
                    "page",
                    full if flag else narrow,
                    checked[name + "_" + k],
                    None,
                )
        assert len(seen) == out["unique"] == len(z.namelist())
    assert sum(populations.values()) == out["inputs"]
    assert set(checked) == set(out["runs"])
    for key, tallies in checked.items():
        v = out["runs"][key]
        for a, k in [
            ("sealed", "issued"),
            ("decisions", "steps"),
            ("ink", "marks"),
            ("citations", "located"),
            ("ambiguous", "ambiguous"),
            ("constrained", "constrained"),
        ]:
            assert tallies[a] == v.get(k, 0)
    print(dict(populations), dict(misses), len(seen), flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        earlier=out["earlier"],
        camera=out["camera"],
        checked={k: dict(v) for k, v in checked.items()},
        files_verified=len(seen),
        missing=dict(misses),
        panels=dict(populations),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
