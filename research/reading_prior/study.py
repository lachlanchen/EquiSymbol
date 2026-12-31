"""Common dependency and release checks. Reader weights and source material stay local."""

import os
from pathlib import Path

from research.visual_dialogue import common as c

from research.conditional_reading import study as old
from research.question_policy import study as policy

NAME = "reading-prior"
R = Path("research/reading_prior")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "1a95929bae117e8e203567183824a6e7532a8702a60def2cc401b7dd315868e3"
TRAIN = "a8196762be15d9417148758048edc21568c80c3473e1b934d567b119a1d60a9c"
ROUTES = "f39ef8af3d802e7761c74ad867ce4652dcef75ac7481eca85b9f9d5e02f847e5"
VERIFY = "ad548e8441c1d93237a58e286178cf682debaeaf7cb408bb0df30edc3e3af8a3"
GRADE = "b2cdd4438ba45b13e301bcafbc66e9a1c740e500493774b2750b3ac9935c5693"
CHECK = "6ee76eeebfd75603df5beab5d5ef37157c59321d02469d84c47685eeaf6ca180"
COURSE = "96e00b64502a1923fbd2bcb3e7dc721a96a208fdef8866b152a8ec1abfb383cb"
PROJECT = "5e25551d72fa9569f327611a5015ba37151ada7785bfd7500484f68af8b81375"
DECODE = "a36a54638c18335d2939f07abf83bc14082458f8ab7617972f2dafeb4388cacb"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 9 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.is_dir()
        and W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PLAN),
            c.check(policy.path("fit"), TRAIN),
            c.check(old.path("project"), PROJECT),
            E / "reading_prior.py",
            E / "question_policy.py",
            E / "context_weights.py",
            policy.R / "study.py",
            old.R / "study.py",
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, **values):
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    out = c.save(path(stage), dict(stage=stage, bindings=b, cost=cost, **values))
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
