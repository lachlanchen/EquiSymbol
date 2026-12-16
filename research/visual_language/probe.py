"""Exercise an installed visual release in a directory with no research checkout.

Only capabilities exposed by the wheel are used here. The caller chooses the
documents before invoking this process. No expected response is supplied.
"""

from __future__ import annotations

import gc
from hashlib import sha256
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter


def stamp(x):
    return sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")
    ).hexdigest()


def one(model, q, img):
    q = model.prepare(q)
    answer = None
    try:
        scene = model.prepare(img)
    except ValueError:
        return dict(error="camera")
    if len(q) + len(scene) > 960:
        return dict(error="width")
    answer = model.read(q, scene)
    assert answer.status == "quoted"
    left = answer.reply.origin[0]["position"]
    right = left + len(answer.visual)
    assert answer.evidence.cells == scene.original.cells[left:right]
    assert answer.visual.cells == scene.working.cells[left:right]
    spelling = answer.spelling()
    return dict(
        error=None,
        left=left,
        right=right,
        visible=answer.visual.fingerprint,
        observed=answer.evidence.fingerprint,
        spelling=spelling.text,
        holes=list(spelling.holes),
    )


def probe(manifest, camera, reuse):
    import torch
    from equisymbol.visual_language import VisualLanguage
    from equisymbol.stream import decode

    torch.set_num_threads(1)
    t = perf_counter()
    m = VisualLanguage.pretrained(camera=camera, reuse=reuse)
    ready = perf_counter()
    s = m.inventory()
    assert s["locked"] and s["camera_mode"] == camera
    assert bool(s["optical_table"]) == reuse
    answers = [one(m, row["question"], Path(row["picture"]).read_bytes()) for row in manifest]
    stop = perf_counter()
    x = json.loads(Path("q.json").read_bytes())
    questions = [x["typed"], decode("tokens", json.dumps(x["tokens"])), decode("ink", "q.html")]
    scene = [m.prepare(view) for view in questions]
    assert len({p.working.visual.fingerprint for p in scene}) == 1
    # The seal is supplied as an image only. Reconstruction must retain that mark.
    mark = decode("mark", "mark.png")
    field = m.prepare(mark, questions[2]).working.visual
    assert field.cells[0] == mark
    c = m.complete(field, [1])
    assert c.filled.cells[:1] == field.cells[:1] and c.filled.cells[2:] == field.cells[2:]
    assert c.filled.cells[1:2] == c.visual.cells
    answer = []
    for p in scene:
        r = m.write(p, maximum=192, pictures_only=True)
        answer.append(dict(visible=r.visual.fingerprint, stop=r.reply.stop, n=len(r.visual)))
    assert answer[0] == answer[1] == answer[2]
    return dict(
        inventory=s,
        reading=answers,
        writing=answer[0],
        writing_inputs=len(scene),
        mark=mark.digest,
        filled=c.filled.fingerprint,
        hidden=c.visual.fingerprint,
        seconds=dict(load=ready - t, reading=stop - ready, total=perf_counter() - t),
        maxrss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
    )


def main():
    start = perf_counter()
    root = Path.cwd().resolve()
    pkg = root / "package" / "equisymbol"
    forbidden = Path(sys.argv[1]).resolve()
    file_set = set()

    def audit(event, args):
        if event.startswith(("socket.connect", "socket.getaddrinfo")):
            raise PermissionError("No network access")
        if event != "open" or not isinstance(args[0], str):
            return
        p = Path(args[0]).absolute()
        if p.is_relative_to(forbidden):
            raise PermissionError("Unexpected training checkout access")
        if p.is_relative_to(pkg) and p.is_file():
            file_set.add(p.relative_to(pkg))

    sys.addaudithook(audit)
    import torch
    import equisymbol

    assert Path(equisymbol.__file__).parent == pkg
    manifest = json.loads(Path("cases.json").read_bytes())
    summaries = {}
    for camera in ("local", "joint"):
        for reuse in (False, True):
            with torch.inference_mode():
                x = probe(manifest, camera, reuse)
            summaries[camera + ("-table" if reuse else "-original")] = x
            gc.collect()
    assert "research" not in sys.modules and "radial" not in sys.modules
    assert all(
        Path(m.__file__).is_relative_to(pkg)
        for n, m in sys.modules.items()
        if n.startswith("equisymbol.") and getattr(m, "__file__", None)
    )
    paths = {str(p): (pkg / p).stat().st_size for p in sorted(file_set)}
    print(
        json.dumps(
            dict(
                runs=summaries,
                opens=paths,
                opened=sum(paths.values()),
                wall=perf_counter() - start,
                hash=stamp(manifest),
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
