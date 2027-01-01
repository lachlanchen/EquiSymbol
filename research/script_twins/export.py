"""Release a camera extension with a sealed, byte-identical language body."""

from base64 import b64encode, b64decode
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from equisymbol.open_reading import bundle as first
from equisymbol.script_twins import bundle
from equisymbol.script_twins.vision import Eye
from equisymbol.paired_stream import PairedStrip
from research.open_reading import driver as original, lines as primary, corpus as d
from research.printed_lines.learning import code
from . import study as s, inventory, fit, reserve, lines, driver
from .study import c, old

NOTICES = [s.E / "NOTICE.txt", s.E / "APACHE-2.0.txt"]


def load(pin):
    doc = s.read("camera", pin)
    panel = s.read("reservation", doc["reservation"])
    forms = inventory.validate(c.read(s.file(panel, reserve.FORMS)))
    eye = Eye(forms.split)
    eye.load_state_dict(load_file(s.file(doc, fit.WEIGHTS)), strict=True)
    assert code(eye) == doc["terminal_parameters"]
    return doc, forms, eye.eval()


def seal(forms, eye):
    base = old.read("export", s.EXPORTED)
    payload = old.file(base, first.MODEL).read_bytes()
    notice = "\n".join(f.read_text() for f in NOTICES)
    raw, meta, parts = bundle.encode(eye, forms, payload, base["model"], notice)
    engine = bundle.js()
    files = {}
    for name, data in [
        (bundle.DELTA, raw),
        (bundle.ENGINE, engine),
        (driver.RUNTIME, original.run(engine)),
    ]:
        files[name] = c.install(s.W / name, lambda fd: fd.write(data))
    assert (
        files[bundle.DELTA] == meta["sha"] and files[bundle.ENGINE] == parts["engine"]
    )
    return dict(
        files=files, model=meta, parts=parts, reader=base["reader"], base=base["model"]
    )


def optical(eye, doc, ask):
    a = old.read("strips", doc["original"])
    b = s.read("strips", doc["strips"])
    stats = {}
    for label, path, at in (
        ("english", old.file(a, primary.X), 0),
        ("simplified", old.file(a, primary.X), primary.N),
        ("adapted", s.file(b, lines.X), 0),
        ("coverage", s.file(b, lines.X), lines.READ),
    ):
        with path.open("rb") as stream:
            stream.seek(at * 32 * 768)
            strips = np.fromfile(stream, "u1", count=16 * 32 * 768).reshape(16, 32, 768)
        _, labels = eye(torch.from_numpy(strips))
        browser = [
            ask(dict(op="frames", ink=b64encode(p.tobytes()).decode()))["ids"]
            for p in strips
        ]
        diff = labels.numpy() != np.asarray(browser)
        stats[label] = dict(
            differences=int(diff.sum()),
            frames=diff.size,
            lines=len(diff),
            identical=int((~diff.any(axis=1)).sum()),
        )
        assert diff.mean() < 0.03
    return stats


def language(forms, ask):
    # The language path must see the same keys as a separate physical input
    # that already uses the base script. Answer pixels must keep the variant.
    change = lines.transcribe(forms, inventory.maps()[1])
    stats = Counter()
    for _, src, qs in d.lesson("zh", Counter()):
        q = qs[0]["q"]
        src = d.clean(src)
        v = [x.translate(change) for x in (src, q)]
        if v == [src, q] or any(forms.body(i) != j for i, j in zip(v, (src, q))):
            continue
        page, query = v

        def request(use, p, q):
            data = ask(
                dict(
                    mapped=use,
                    page=dict(kind="text", text=p),
                    pageId=c.digest(p),
                    query=dict(kind="text", text=q),
                    queryId=c.digest(q),
                )
            )
            assert data["status"] == "chosen" and data["reused"]
            r = PairedStrip.loads(b64decode(data["eqr"]))
            assert r.original.fingerprint == r.reading.fingerprint == data["view"]
            assert data["answer"] == p[data["first"] : data["end"]]
            return data

        a = request(False, src, q)
        b = request(True, page, query)
        assert all(
            a[k] == b[k] for k in ("first", "end", "logMass", "runs", "inputsSeen")
        )
        stats["same_reading"] += 1
        stats["changed_answer_pixels"] += a["view"] != b["view"]
        stats["changed_input"] += (
            a["p"]["text"] != b["p"]["text"] or a["q"]["text"] != b["q"]["text"]
        )
        if stats["same_reading"] >= 16:
            break
    assert stats["changed_input"] == 16
    return stats


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "export",
        s.R / "export.py",
        s.R / "fit.py",
        s.R / "lines.py",
        s.R / "inventory.py",
        s.R / "reserve.py",
        s.E / "vision.py",
        *driver.SOURCES,
        *original.SOURCES,
        *NOTICES,
        *(p.relative_to(Path.cwd()) for p in bundle.SOURCES),
        "tests/test_formpack.py",
        "equisymbol/paired_stream.py",
        c.check(s.path("camera"), pin),
    )
    torch.set_num_threads(1)
    doc, forms, eye = load(pin)
    tic = perf_counter()
    data = seal(forms, eye)
    seconds = perf_counter() - tic
    with driver.session(data, True) as (init, ask):
        sensor = optical(eye, doc, ask)
        print("images", sensor, flush=True)
        stats = language(forms, ask)
    with driver.session(data, False) as (start, ask):
        other = language(forms, ask)
        assert stats == other
    s.finish(
        "export",
        t,
        b,
        **data,
        camera=pin,
        reservation=doc["reservation"],
        seconds=seconds,
        images=sensor,
        practice=stats,
        runtime=[init, start],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
