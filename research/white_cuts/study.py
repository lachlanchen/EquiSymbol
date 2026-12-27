"""Shared checks on a photographic glyph stream."""

import os
from pathlib import Path

import cv2
import numpy as np
from equisymbol import white_cuts as w
from research.visual_dialogue import common as c

E = c.BASE / "white-cuts"
D = c.HOME / "white-cuts"
R = Path("research/white_cuts")
A = Path("equisymbol/visual_dialogue")
SOURCE = "3659eccc2153f344347c134a36f0f9490ea0bcac35846d506ef2229a028aa00d"


def begin(stage, more):
    t = c.start()
    assert not (E / (stage + ".json")).exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    c.check(E / "protocol.md", SOURCE)
    proof = c.read(E / "proof.json")
    for file, record in proof["modules"].items():
        c.check(file, record["source"])
    D.mkdir(exist_ok=True, parents=True, mode=0o700)
    assert D.stat().st_mode & 0o077 == 0
    cv2.setNumThreads(1)
    return t, c.common() | c.pins(
        [
            E / "protocol.md",
            E / "proof.json",
            *proof["modules"],
            R / "__init__.py",
            R / "study.py",
            *(
                A / (name + ".py")
                for name in ("reading", "fragment_page", "layout", "ink", "exchange")
            ),
            "equisymbol/white_cuts.py",
            "equisymbol/language.py",
            "equisymbol/glyph_page.py",
            "radial/stream_folio.py",
            *more,
        ]
    )


def stamp(stage, t, bindings, **kw):
    c.verify(bindings)
    print(
        stage,
        c.save(
            E / (stage + ".json"),
            dict(stage=stage, cost=c.cost(t), bindings=bindings, **kw),
        ),
        flush=True,
    )


def audit(packet, original):
    tape = w.tape.Stream.unpack(packet)
    assert original.mode == "RGB" and original.size == tape.size and not tape.fragments
    assert len(tape.marks) == tape.count <= 4096
    width, height = tape.size
    plane = np.full((height, width, 3), 255, dtype=np.uint8)
    used = np.zeros((height, width), dtype=bool)
    for g, p in zip(tape.marks, tape.places, strict=True):
        x, y, a, b = p.box
        assert 0 <= x < a <= width and 0 <= y < b <= height
        assert (a - x, b - y) == (g.width, g.height) and max(g.width, g.height) <= 2000
        tile = np.frombuffer(g.rgba, dtype=np.uint8).reshape(b - y, a - x, 4)
        assert (tile[:, :, 3] == 255).all() and not used[y:b, x:a].any()
        rgb = tile[:, :, :3]
        assert rgb.tobytes() == original.crop(p.box).tobytes()
        assert all(
            (side != 255).any() for side in (rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])
        )
        plane[y:b, x:a] = rgb
        used[y:b, x:a] = True
    assert plane.tobytes() == original.tobytes()
    return dict(
        pixels=width * height,
        covered=int(used.sum()),
        wire=sum(map(len, packet.values())),
        marks=tape.count,
        positions=c.digest(packet["page.bin"]),
    )


def totals(rows):
    out = {}
    for k in ("pixels", "covered", "marks", "wire", "previous_wire", "previous_marks"):
        a = np.array([x[k] for x in rows], dtype=np.int64)
        out[k] = dict(
            total=int(a.sum()),
            median=float(np.median(a)),
            max=int(a.max()),
            min=int(a.min()),
        )
    out["fraction"] = out["wire"]["total"] / out["previous_wire"]["total"]
    return out
