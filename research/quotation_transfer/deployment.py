"""Exercise the public command on actual first paired later-font replies, without grades."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import subprocess
import sys
from zipfile import ZipFile

from PIL import Image

from . import emit as m
from .train import c, OUT, HERE, start, WEIGHTS
from research.visible_answer.recount import extract


def verify(pin):
    tick = start()
    proof = c.read(OUT / "recount.json", pin)
    c.verify(proof["bindings"])
    result = c.read(OUT / "result.json", proof["result"])
    c.verify(result["bindings"])
    assert result["decision"]["selected"] == "prints" and proof["paired"] == 144
    release = c.read(OUT / "freeze.json", result["freeze"])
    c.verify(release["bindings"])
    model = WEIGHTS / "prints"
    fit = c.read(OUT / "fit.json", result["fit"])
    state = c.read(model / "fit.json", fit["states"]["prints"])
    c.check(model / "visual.safetensors", state["files"]["visual.safetensors"])
    cases = []
    seen = Counter()
    pins = c.pins(
        [
            OUT / "recount.json",
            OUT / "result.json",
            OUT / "fit.json",
            OUT / "freeze.json",
            model / "fit.json",
            model / "visual.safetensors",
            HERE / "deployment.py",
            "equisymbol/short_answer.py",
            "equisymbol/answer_ink.py",
            "equisymbol/visible_reply.py",
        ]
    )
    with ZipFile(c.check(m.DEST / m.FILES[1], release["files"][m.FILES[1]])) as z:
        for idx, entry in enumerate(
            c.consume(m.DEST / m.FILES[0], release["files"][m.FILES[0]])
        ):
            group = entry["group"]
            if entry["mode"] != "choice" or group in seen:
                continue
            for v in ("original", "mixed"):
                row = entry["views"][v]
                pred = row["readers"]["prints"]
                input = extract(z, row["input"])
                expected = extract(z, pred["packet"])
                with TemporaryDirectory() as folder:
                    path = Path(folder) / "reply.eqg"
                    out = path.with_name("return")
                    path.write_bytes(input.payload)
                    args = [
                        sys.executable,
                        "-m",
                        "equisymbol.short_answer",
                        str(path),
                        "--out",
                        str(out),
                        "--model",
                        str(model),
                    ]
                    before = perf_counter()
                    message = subprocess.check_output(args)
                    wall = perf_counter() - before
                    selected = json.loads(message)
                    chosen = (out / "answer.eqg").read_bytes()
                    pos = selected["start"], selected["stop"]
                    assert (
                        chosen == expected.payload
                        and c.digest(chosen) == pred["packet"]
                    )
                    assert selected == json.loads((out / "selection.json").read_bytes())
                    assert all(
                        selected[k] == pred[k] for k in ("start", "stop", "mass")
                    )
                    assert selected["output"] == expected.ink.fingerprint
                    assert selected["source"] == input.ink.fingerprint
                    assert input.ink.cells[pos[0] : pos[1]] == expected.ink.cells
                    canvas = expected.ink.canvas(columns=min(32, len(expected.ink)))
                    with Image.open(out / "answer.png") as im:
                        assert (
                            im.size == canvas.size
                            and im.mode == canvas.mode
                            and im.tobytes() == canvas.tobytes()
                        )
                    cases.append(
                        dict(
                            index=idx,
                            group=group,
                            view=v,
                            source=row["input"],
                            packet=pred["packet"],
                            wall_s=wall,
                            select_s=selected["seconds"],
                            image=c.sha(out / "answer.png"),
                        )
                    )
                    seen[group] += 1
                    print(group, v, round(wall, 2), flush=True)
    assert seen == Counter(dict.fromkeys(m.GROUPS, 2))
    c.verify(pins)
    print(
        c.save(
            OUT / "deployment.json",
            dict(recount=pin, first=cases, bindings=pins, cost=c.cost(tick)),
        )
    )


if __name__ == "__main__":
    verify(*sys.argv[1:])
