"""Immutable comparison records. The photograph archive remains local."""

from pathlib import Path
from zipfile import ZipFile
from contextlib import contextmanager
import os

from research.document_eye import evidence as e, pathways as p, study as z
from research.document_eye.study import c

A = c.BASE / "reading-glance"
R = Path("research/reading_glance")
W = c.HOME / "reading-glance"
RULE = "590af8f4a8899302e7d7a4b18bbb1b700ffd66a4e2c28982e0725a342ddd7fbc"
RESERVATION = "b68f256bebdf0387090b503703c5ef35209b21a88ecf1aed16a08bc12e889c16"
ARMS = ("guided", "whole", "wide", "density", "other_q", "other_p", "original")
ANSWERS = "traces.jsonl.gz"
INK = "replies.zip"
SEED = 512061


def order(i):
    k = i % len(ARMS)
    return ARMS[k:] + ARMS[:k]


def path(stage):
    return A / (stage + ".json")


def start(stage, *files, gpu=False):
    t = c.start()
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert v == "0" if gpu else v in ("", "-1")
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    assert not path(stage).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
        and W.stat().st_uid == os.getuid()
    )
    c.check(A / "protocol.md", RULE)
    c.check(z.path("reservation"), RESERVATION)
    check = c.orjson.loads(path("kernel").read_bytes())
    lean = Path("research/formal/ReadingGlance.lean")
    c.check(lean, check["modules"][str(lean)]["source"])
    bound = c.pins(
        [
            A / "protocol.md",
            path("kernel"),
            lean,
            R / "study.py",
            R / "__init__.py",
            z.path("reservation"),
            z.path("write"),
            z.path("seal"),
            z.R / "study.py",
            z.R / "raw.py",
            z.R / "evidence.py",
            z.R / "pathways.py",
            z.S / "pages.py",
            z.S / "glance.py",
            z.S / "companion.py",
            z.S / "runtime.py",
            "equisymbol/language.py",
            "equisymbol/reading_recipes.py",
            "equisymbol/sightline_model.py",
            "equisymbol/visible_reply.py",
            "equisymbol/visual_dialogue/surface.py",
            "equisymbol/visual_dialogue/reading_field.py",
            "equisymbol/visual_dialogue/sightline.py",
            "equisymbol/visual_dialogue/print_run.py",
            "equisymbol/visual_dialogue/prompt.py",
            "radial/stream_exchange.py",
            "radial/stream_folio.py",
            "radial/stream_tape.py",
            "radial/stream_visible_law.py",
            *files,
        ]
    )
    return t, c.common() | bound


def publish(stage, t, bound, **details):
    c.verify(bound)
    print(
        stage,
        c.save(
            path(stage), dict(stage=stage, cost=c.cost(t), bindings=bound, **details)
        ),
        flush=True,
    )


def read(stage, pin):
    assert len(pin) == 64
    info = c.read(path(stage), pin)
    assert info["stage"] == stage and info["bindings"][str(A / "protocol.md")] == RULE
    c.verify(info["bindings"])
    return info


def private(info, key):
    return c.check(W / key, info["files"][key])


def enrollment(pin):
    seal = z.read("seal", pin)
    assert seal["verified"] and seal["sample"] == RESERVATION
    record = z.read("write", seal["write"])
    assert record["files"] == seal["files"] and record["reservation"] == RESERVATION
    src = z.read("reservation", RESERVATION)
    units = e.units(src)
    rows = list(z.lines(record, e.RECORD))
    assert len(units) == len(rows) == seal["photos"] == 256
    return src, record, units, rows


@contextmanager
def inputs(pin):
    src, record, units, rows = enrollment(pin)
    with ZipFile(z.file(src, "sample.zip")) as photos, e.archive(
        record, e.BANK
    ) as bank, e.archive(record, e.SCORES) as scores:

        def item(i):
            row = rows[i]
            case = units[i]
            stored, digest = e.load(bank, i)
            matrix, key = e.load(scores, i)
            data = photos.read(case["sha"])
            assert c.digest(data) == row["photo"] == case["sha"]
            assert digest == row["bank"] and key == row["scores"]
            assert row["index"] == case["index"] == i and row["question"] == case["ink"]
            return dict(
                photo=data,
                frames=stored["frames"],
                question=case["binary"],
                weight={
                    which: matrix[e.key_of("predict", which)][:, 0] for which in p.VIEWS
                },
            )

        yield item, units
