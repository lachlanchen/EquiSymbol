"""Repack only the trained language tensors for the released browser programs."""

import gzip
import json
from struct import pack as header, unpack_from
import sys
from pathlib import Path

from safetensors.torch import load_file
from research.open_reading import reader, driver, export, study as base
from equisymbol.open_reading import pack, bundle
from equisymbol.coherent_reading import bundle as paired, installation
from . import study as s
from .study import c

META = "experiment.json"
UPDATE = "candidate.bin"


def matched(entry, weights, meta):
    prior = gzip.decompress(entry)
    prefix, settings, program, atlas, m = unpack_from("<8sIIII", prior)
    assert prefix == b"EQBOOK01" and m == len(weights)
    assert 24 + settings + program + atlas + m == len(prior)
    before = prior[-m:]
    cfg = json.loads(prior[24 : 24 + settings])
    eye = sum(row[1] for row in cfg["tensors"] if row[0] < 100)
    assert before[:eye] == weights[:eye] and cfg["weightSha"] == c.digest(before)
    for k, x in json.loads(json.dumps(meta)).items():
        if k != "weightSha":
            assert cfg[k] == x, k
    assert c.digest(weights) == meta["weightSha"] != cfg["weightSha"]
    common = prior[:-m]
    assert common.count(cfg["weightSha"].encode()) == 1
    repacked = (
        common.replace(cfg["weightSha"].encode(), meta["weightSha"].encode()) + weights
    )
    out = gzip.compress(repacked, compresslevel=6, mtime=0)
    spec = dict(size=len(out), raw=len(repacked), sha=c.digest(out))
    return out, spec, eye, before


def for_studio(was, old_weights, new_weights, eye, model):
    blob, details, tilt, engine, _ = installation.installed()
    assert (
        details["base"] == was["sha"]
        and paired.digest(paired.editor(blob, details, tilt)) == engine
    )
    full = gzip.decompress(blob)
    tag, size, b, cam, head = unpack_from("<8sIIII", full)
    assert (
        tag == b"EQLINK01" and 24 + size + b + cam + head == len(full) == details["raw"]
    )
    cfg = json.loads(full[24 : 24 + size])
    assert cfg["old"] == eye
    piece = full[24 + size :]
    assert cfg["compiled"] == c.digest(piece[:b])

    def pins(weights):
        active = piece[b : b + cam] + weights[eye:] + piece[b + cam :]
        return dict(
            raw=c.digest(weights),
            weights=c.digest(active),
            language=c.digest(weights[eye:]),
        )

    assert all(cfg[k] == v for k, v in pins(old_weights).items())
    cfg.update(pins(new_weights))
    body = json.dumps(
        cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert len(body) == size
    update = header("<8sIIII", tag, size, b, cam, head) + body + piece
    packed = gzip.compress(update, compresslevel=6, mtime=0)
    layout = dict(
        sha=c.digest(packed), size=len(packed), raw=len(update), base=model["sha"]
    )
    test = c.digest(paired.editor(packed, layout, tilt))
    return packed, layout, tilt, test


def paths(spec):
    return "read-" + spec["sha"][:16] + ".eqm"


def main(pin, *, control=False):
    stage, source, prefix = (
        ("repack", "control", "control.") if control else ("pack", "fit", "")
    )
    update_key, meta_key = prefix + UPDATE, prefix + META
    t, b = s.begin(
        stage,
        s.R / "pack.py",
        s.R / "fit.py",
        s.path(source),
        s.R / "repack.py",
        s.path("initial"),
        base.R / "export.py",
        base.R / "reader.py",
        c.check(base.path("camera"), s.LENS),
        c.check(base.path("export"), s.OLD),
        *(Path(f).resolve().relative_to(Path.cwd()) for f in paired.SOURCES),
        "equisymbol/coherent_reading/installation.py",
        "equisymbol/coherent_reading/restore.py",
        c.check(
            installation.RELEASE / "browser.json", installation.BROWSER
        ).relative_to(Path.cwd()),
        "equisymbol/open_reading/pack.py",
        *driver.SOURCES,
    )
    book = s.follow(source, pin)
    state = s.read("initial", book["start"])
    assert (
        state["initial"] == book["initial"]
        and state["codes"] == book["codes"]
        and state["parent"] == book["parent"] == s.FIT
    )
    origin = base.read("export", s.OLD)
    reservation, eye, net, grid, trie, _ = export.restore(s.LENS, s.FIT)
    assert reservation == book["reservation"]
    net.load_state_dict(load_file(s.file(book, book["weights"])), strict=True)
    assert reader.code(net) == book["terminal"]
    meta, weights = pack.encode(eye, net, grid, trie)
    q = base.file(origin, bundle.MODEL).read_bytes()
    out, spec, offset, before = matched(q, weights, meta)
    patch, update, tilt, engine = for_studio(
        origin["model"], before, weights, offset, spec
    )
    fname = paths(spec)
    files = {
        fname: c.install(s.W / fname, lambda f: f.write(out)),
        update_key: c.install(s.W / update_key, lambda f: f.write(patch)),
        meta_key: c.save(s.W / meta_key, dict(spec={**spec, "file": fname})),
    }
    assert files[fname] == spec["sha"] and files[update_key] == update["sha"]
    assert base.file(origin, driver.ENGINE).read_bytes() == driver.run(bundle.js())
    print(offset, spec["size"], len(weights), flush=True)
    s.finish(
        stage,
        t,
        b,
        fit=pin,
        start=book["start"],
        source=source,
        filespec=meta_key,
        patch=update_key,
        files=files,
        lens=s.LENS,
        original=s.OLD,
        model=spec,
        update=update,
        tilt=tilt,
        engine=engine,
        calibrated=False,
        language=len(weights) - offset,
        weights=c.digest(weights),
        camera_bytes=offset,
        coefficients=len(weights),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
