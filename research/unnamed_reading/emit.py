"""Replay the Page reader with one spelling replaced by its observed ink."""

from pathlib import Path
import json
import os
import sys
import torch

from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.field_communication import emit as control
from research.page_memory import documents as d
from equisymbol import scan_plane as plane
from radial.stream_folio import Folio
from . import probes

PLAN = "57bef71ec56794cecd5b9fed8330125d5014c94fef4bfdaa1998637470c83e5d"
PUBLIC = Path("evidence/stream-v1/unnamed-reading")
PRIVATE = Path(".local/stream-v1/unnamed-reading")
OUT = PUBLIC / "responses.json"
ROWS = PRIVATE / "answers.gz"
IMAGES = PRIVATE / "glyphs.zip"
FILES = (ROWS, IMAGES)


def bind(pin):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN:
        raise RuntimeError("The protocol must match and checks must run")
    proof = sha(PUBLIC / "projection.md")
    if proof != "de7ee49cfacb4e5ac553528a663386636b01c25ab19e6c2db3792ee29b8ce3ea":
        raise RuntimeError("Changed collision measurement")
    a = control.bind(pin)
    return dict(
        **{k: a[k] for k in ("source", "documents", "model")},
        plan=PLAN,
        projection=proof,
        code={
            str(p.resolve().relative_to(Path.cwd())): sha(p)
            for p in [
                Path(__file__),
                Path(probes.__file__),
                Path(control.__file__),
                Path("equisymbol/scan.py"),
                Path("equisymbol/whole_page.py"),
                Path("equisymbol/field_system.py"),
                Path("equisymbol/scan_plane.py"),
            ]
        },
    )


def panel(rows):
    keys = [x for x in rows if x["timing"] is not None]
    assert (
        len(keys)
        == len({x["document"] for x in keys})
        == len({x["timing"] for x in keys})
        == 256
    )
    return sorted(keys, key=lambda x: x["timing"])


def header(x):
    return {k: x[k] for k in (*control.BIND, "timing")}


def compare(a, b):
    assert control.endpoint(a) == control.endpoint(b), list(
        k for k in a if a[k] != b.get(k)
    )[:5]


def evidence(archive, change):
    g = change.ink.anonymous()
    return dict(site=int(change.site), ink=archive.glyphs(Folio((g,))))


def encode(row):
    return json.loads(json.dumps(row, allow_nan=False))


@torch.inference_mode()
def probe(model, x, original, raw, archive):
    q = x["question"]
    assert x["query"] == plane.signature(plane.picture_query(q))
    before = model.read(q, raw)
    first = encode(d.record(before, archive))
    compare(first, original["outputs"]["page"]["auto"])
    a = dict(source=header(x), first=first, runs={})
    opened = None
    if first["camera"] == "scan" and first["status"] == "ok":
        opened = model.open(raw)
        assert opened.camera == "scan" and not opened.native.changes
        base = opened.native
    else:
        base = None
    reason, plan = probes.choices(base, first)
    a["stratum"] = reason
    if base is not None:
        probes.sealed(first, None, base, archive, d.witness)
    for name, change in plan.items():
        # A new view for each probe. No edits are accumulated.
        revised = opened.replace(change.site, change.ink)
        assert len(revised) == len(opened)
        undo = revised.replace(change.site, None)
        assert (
            not base.changes
            and not undo.native.changes
            and undo.native.page is base.page
        )
        assert undo.native.ink is base.ink
        result = revised.ask(q)
        result.update(camera=opened.camera, logit=opened.logit)
        ans = encode(probes.serial(result, archive, d.witness))
        probes.sealed(ans, change, base, archive, d.witness)
        a["runs"][name] = dict(**evidence(archive, change), answer=ans)
    return a


def main(pin):
    os.umask(0o077)
    _, t = d.c.setup((OUT, *FILES), cpu=False)
    b = bind(pin)
    items, base, _ = control.data(b)
    q = panel(items[0])
    rows = []
    with d.job(0.73) as run:
        assert run.world == 1
        start = d.energy(run.gpus)
        m = d.release.restore(read(d.release.OUT), "page", run.device, capture=True)
        with d.witness.Store(IMAGES, True) as archive:
            for x in q:
                rows.append(probe(m, x, base[x["index"]], items[1][x["page"]], archive))
                if len(rows) % 32 == 0:
                    print("pages", len(rows), flush=True)
                    d.c.device_cost(t, 2700)
        cost = d.c.device_cost(t, 2700)
        assert cost["cgroup_peak"] <= 16 << 30
        files = dict(rows=save_rows(ROWS, rows), pictures=sha(IMAGES))
        assert list(load_rows(ROWS, files["rows"])) == rows and sum(
            f.stat().st_size for f in FILES
        ) < (2 << 30)
        n = sum(len(x["runs"]) for x in rows)
        write(
            OUT,
            dict(
                bindings=b,
                complete=True,
                files=files,
                requests=len(q),
                changes=n,
                board=[start, d.energy(run.gpus)],
                cost=d.c.device_cost(t, 2700),
            ),
        )
        print("responses", len(q), n, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
