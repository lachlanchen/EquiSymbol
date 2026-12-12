"""Check a captured browser export against fitted CLI results and original drawings."""

from __future__ import annotations
import sys
import time

from radial.stream_folio import Folio
from radial.stream_sign_readings import native, load_input, readings, RecurrentSign, WEIGHTS, PIN
from research.stream_bronze import LOCAL, PUBLIC, sha, read, write, safe, receipt, art, lines, imported


def main(pin, folder):
    start = time.perf_counter()
    cg = safe()
    assert folder.isidentifier() and sha(PUBLIC / "replay.json") == pin
    answers = read(PUBLIC / "replay.json")
    local = LOCAL / folder
    saved = LOCAL.parent / "studio"
    joint = native()
    for x in answers["command"]:
        cfg = local / ("app-" + str(x["id"])) / "readings.json"
        assert sha(cfg) == x["manifest"]
        for k, v in read(cfg)["files"].items():
            assert sha(cfg.parent / k) == v
    results = {}
    a, b = [load_input(joint, local / f"0-{i}.eqg") for i in (0, 1)]
    newline = joint.alphabet.spelling.cell("\n").anonymous()
    for name, z in [("pair", [a, b]), ("reverse", [b, a]), ("repeated", [a, b, a]), ("4-0", [])]:
        photo = saved / f"reading-input-{name}.eqg"
        reply = saved / f"reading-{name}.eqg"
        assert photo.read_bytes() == (local / (name + ".eqg")).read_bytes()
        if z:
            trial = Folio(tuple(c for y in z for c in (*y.cells, newline)))
            assert load_input(joint, photo) == trial
        key = "app-0" if z else "app-4"
        assert reply.read_bytes() == (local / key / "options-0.eqg").read_bytes()
        results[name] = dict(input=sha(photo), choices=sha(reply))
    law = RecurrentSign.load(WEIGHTS, PIN)
    images = art()
    n = u = 0
    addresses = []
    for i, s in enumerate(lines("test")):
        d, _, found, _ = imported(joint.alphabet.spelling, images, s)
        if not found:
            continue
        groups = readings(law, joint, [d])
        for q in groups:
            assert all(d.cells[j].rgba == q.glyph.rgba for _, j in q.locations)
            if q.answer:
                assert law.preview(d, q.glyph, q.answer).strip_labels() == d.strip_labels()
            addresses.append(
                dict(ordinal=i, sign=q.glyph.digest, positions=len(q.locations), proposed=bool(q.answer))
            )
            n += len(q.locations)
            u += int(q.answer is not None)
    out = PUBLIC / "desktop.json"
    assert not out.exists() and n == 3
    write(
        out,
        dict(
            replay=pin,
            inputs={
                k: sha(k)
                for k in (
                    __file__,
                    "radial/stream_desk.py",
                    "radial/desk/index.html",
                    "radial/desk/desk.js",
                )
            },
            downloads=results,
            original_sites=n,
            original_suggestions=u,
            unscored=addresses,
            cost=receipt(cg, start),
        ),
    )
    print("closed", sha(out), n, u)


if __name__ == "__main__":
    main(*sys.argv[1:])
