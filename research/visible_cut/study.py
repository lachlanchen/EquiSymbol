from pathlib import Path
import os
from research.press_test.study import c
from research.press_test import study as s

E = c.BASE / "visible-cut"
P = c.HOME / "visible-cut"
R = Path("research/visible_cut")
RULE = "c27ca8cc9146e439ba192a3219f7a5f5032ddc50eca03dd9515b8da7f10f5a96"
FORMS = ("typed", "ids", "glyphs", "grid", "serif", "jpeg")
DIRECT = FORMS[:3]


def start(phase, *extra):
    tick = c.start()
    assert int(c.cost(tick)["memory.max"]) <= 10 << 30
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    os.umask(0o077)
    assert not file(phase).exists()
    P.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        not P.is_symlink()
        and not P.stat().st_mode & 0o077
        and P.stat().st_uid == os.getuid()
    )
    return tick, c.common() | c.pins(
        [
            c.check(E / "protocol.md", RULE),
            R / "study.py",
            R / "__init__.py",
            s.R / "study.py",
            s.R / "cmrc.py",
            *extra,
        ]
    )


def file(phase):
    return E / (phase + ".json")


def read(phase, pin):
    receipt = c.read(file(phase), pin)
    assert (
        receipt["stage"] == phase
        and receipt["bindings"][str(E / "protocol.md")] == RULE
    )
    c.verify(receipt["bindings"])
    return receipt


def finish(phase, t, b, **data):
    c.verify(b)
    pin = c.save(file(phase), dict(stage=phase, cost=c.cost(t), bindings=b, **data))
    read(phase, pin)
    print(phase, pin, flush=True)


def reopen(issued):
    return list(c.consume(P / "answers.gz", issued["files"]["answers.gz"]))


def input_of(z, row, form, stream):
    if form == "ids":
        from radial.ilm.tokens import vocabulary, Pieces

        v = list(vocabulary().encode(row["passage"]))
        assert Pieces.native(v).text == row["passage"]
        return v
    if form == "glyphs":
        assert stream
        return stream
    return s.payload(z, row, form)
