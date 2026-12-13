"""Authorize the compressed handwriting reader with a complete development/external chain."""

import time
import sys
from research import grade_stream_brush_path as grade
from research import export_stream_writing_camera as old
from research.stream_legend import read, write, sha
from radial.stream_portable_ink import load, FORMAT
from research.emit_stream_inline import cpu, receipt

SHARED = grade.observed.ROOT / "camera"
CARD = SHARED / "reader.json"
RELEASE = grade.observed.PUB / "camera.json"
PROGRAMS = (
    *old.IMPLEM,
    "radial/stream_shared_brush.py",
    "radial/stream_portable_ink.py",
    "radial/stream_fast_field.py",
    "radial/stream_field_cpu.c",
    "research/export_stream_portable_ink.py",
)


def verify(pin):
    if not __debug__ or not pin or sha(RELEASE) != pin:
        raise ValueError("Verify the release before deployment")
    z = read(RELEASE)
    assert z["programs"] == {p: sha(p) for p in PROGRAMS}
    assert sha(CARD) == z["profile"]["sha256"] and sha(grade.RESULT) == z["result"]
    assert (SHARED / "encoder.safetensors").samefile(grade.observed.choice.MODEL)
    b = load(CARD, sha(CARD))
    assert old.fingerprint(b, CARD) == z["profile"]
    return z


def run(pin):
    t = time.perf_counter()
    cg = cpu()
    if not __debug__ or sha(grade.RESULT) != pin:
        raise ValueError("Need independent measured result")
    assert not RELEASE.exists()
    r = read(grade.RESULT)
    assert r["code"] == sha(grade.__file__) and r["file"] == sha(grade.RAW)
    assert all(r["checks"].values()) and r["eligible"] and len(r["checks"]) == 9
    for metrics in r["sets"].values():
        for tag in ("faces", "dense"):
            assert metrics["contrasts"][tag]["delta"] >= -0.015
    freeze, _, _ = grade.observed.sealed(r["freeze"])
    choice = grade.observed.choice.verify(freeze["pins"]["option"])
    assert choice["selected"] == r["selected"] == freeze["pins"]["selected"]
    z = choice["paths"][r["selected"]]
    size = z["size"]
    assert z["family"] == "shared" and z["decision"]["eligible"] and size["ratio"] >= 10
    assert sha(old.ADDRESS) == old.PARENT
    SHARED.mkdir(exist_ok=True)
    old.link(grade.observed.choice.MODEL, SHARED / "encoder.safetensors")
    old.link(old.ADDRESS.parent / "names.json", SHARED / "names.json")
    card = dict(
        format=FORMAT,
        width=128,
        classes=24956,
        threshold=z["scores"]["threshold"],
        approved=True,
        option=freeze["pins"]["option"],
        route=r["selected"],
        parameters=size["continuous"],
        addresses=size["addresses"],
        result=pin,
        files={p: sha(SHARED / p) for p in ("names.json", "encoder.safetensors")},
    )
    if not CARD.exists():
        write(CARD, card)
    assert read(CARD) == card
    loaded = load(CARD, sha(CARD))
    profile = old.fingerprint(loaded, CARD)
    assert profile["continuous"] == sum(t.numel() for t in loaded.camera.reader.model.parameters())
    assert size["bytes"] == sum(p.nbytes for p in loaded.camera.reader.model.state_dict().values())
    write(
        RELEASE,
        dict(
            result=pin,
            choice=card["option"],
            programs={s: sha(s) for s in PROGRAMS},
            profile=profile,
            sizes=size,
            cost=receipt(cg, t),
        ),
    )
    print(verify(sha(RELEASE))["profile"], sha(RELEASE))


if __name__ == "__main__":
    run(*sys.argv[1:])
