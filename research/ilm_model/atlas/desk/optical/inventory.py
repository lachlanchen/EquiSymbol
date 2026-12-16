"""Rebuild the physical visual register before measuring a single screenshot."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from collections import Counter
import json
import subprocess
import base64

import numpy as np
from PIL import Image
import torch
from equisymbol import optics, registry
from radial import build_recheck as lib
from radial import build_line_pen as scan
from radial.ilm.impressions import mask
from radial.stream_folio import Glyph
from research.glyph_law.inputs import bounds, receipt
from research.stream_legend import sha, read, write

HERE = Path("research/ilm_model/atlas/desk/optical")
LOCAL = Path(".local/stream-v1/ilm/model/atlas/desk/optical")
PUBLIC = Path("evidence/stream-v1/ilm/model/atlas/desk/optical")
BANK = LOCAL / "bank"
INDEX = PUBLIC / "index.json"
MARK = Path("evidence/stream-v1/ancient/chronicle/faces/example/water-first.png")
SIGNED = "ac33283ac302b93c547fe3522fd825df66c54cab4cccec13c105b8d366fa333e"
SOURCE = "a91ea15d2232cc6e192db23bb7c57c310980756d1f99a1df5c56dcd2caced63d"
PLAN = PUBLIC / "protocol.md"
KEYS = ["wasm", "weights", "descriptors", "scales"]
N = lib.ROWS
SCRIPT = HERE / "index.cjs"


def digest(raw):
    return sha256(raw).hexdigest()


def paths(*files):
    result = {}
    for item in files:
        p = Path(item)
        if p.is_absolute():
            p = p.relative_to(Path.cwd())
        result[p.as_posix()] = sha(p)
    return result


def binding():
    assert __debug__ and sha(PLAN) == lib.PROTOCOL and sha(MARK) == SIGNED
    assert sha(lib.INDEX) == lib.INITIAL and sha(lib.DEFAULT[0]) == lib.DEFAULT[1]
    assert sha(scan.PREDICT[0]) == scan.PREDICT[1] == scan.DETECTOR
    return paths(
        PLAN,
        MARK,
        lib.INDEX,
        lib.DEFAULT[0],
        scan.PREDICT[0],
        SCRIPT,
        __file__,
        lib.__file__,
        lib.KERNEL,
        lib.SCRIPT,
        scan.__file__,
        lib.web.__file__,
        lib.web.HOME / "line_scan.cpp",
        lib.web.HOME / "line_scan.js",
        "radial/ilm/impressions.py",
        "radial/stream_folio.py",
        "equisymbol/relations.py",
        "equisymbol/optics.py",
        "equisymbol/registry.py",
        "models/glyph-stream/tiles/manifest.json",
        "models/glyph-stream/tiles/palette.bin",
        "tests/recheck.cjs",
        "tests/test_recheck.py",
    )


def packed(folder, with_script=True):
    body = {k: (folder / k).read_bytes() for k in KEYS}
    if with_script:
        body["script"] = lib.SCRIPT.read_bytes()
    return lib.web.pack_blobs(body)


def payment(folder):
    sizes = {k: (folder / k).stat().st_size for k in KEYS}
    blob = packed(folder)
    return dict(
        full_vectors=N * 64 * 4,
        address_file=lib.INDEX.stat().st_size,
        shared_pictures=N * 256,
        packed_index=sum(sizes[k] for k in KEYS[2:]),
        components=sizes,
        raw=sum(sizes.values()),
        with_script=blob["bytes"],
        compressed=len(base64.b64decode(blob["payload"])),
        b64=len(blob["payload"]),
        json_bytes=len(json.dumps(blob, separators=(",", ":")).encode()),
        package=blob["sha256"],
        encoder_parameters=lib.PARAMETERS,
        wasm_memory=lib.MEMORY,
        cache_capacity=512,
        cache_payload_limit=512 * 64 * 4,
        dense_extra_memory=8 << 20,
    )


def prepare(folder, limit=N):
    assert 1 <= limit <= N
    folder.mkdir(parents=True, exist_ok=False)
    content = lib.runtime()
    d = lib.runtime(verify=True)
    assert content["weights"] == d["weights"]
    content["diagnostic"] = d["wasm"]
    for k, v in scan.line_files().items():
        content["line-" + k] = v
    content["atlas"] = lib.web.inventory()["atlas"]
    assert len(content["atlas"]) == 256 * (N + 2)
    with Image.open(MARK) as im:
        g = Glyph.from_image(im.convert("RGBA"))
    content["external"] = g.rgba
    content["external.json"] = json.dumps(dict(width=g.width, height=g.height)).encode()
    for k, v in content.items():
        (folder / k).write_bytes(v)
    subprocess.run(["node", SCRIPT, folder, str(limit)], check=True, timeout=1800)
    return content


def scales(vectors):
    peak = np.max(np.abs(vectors), axis=-1)
    s = np.full(len(peak), 5, dtype="i8")
    for i in range(6, 10):
        s[peak * (1 << i) <= 127] = i
    assert np.min(s) >= 6
    return s


def quantize(x):
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype("i8")


def top(score):
    k = int(np.argmax(score))
    n = int(np.sum(score == score[k]))
    return dict(index=k, ties=n, slot=k + 1 if n == 1 else None, value=float(score[k]))


def verify_query(v, shifts, codes, out):
    q = np.array(out["query"], dtype="f8")
    U = quantize(16384 * q)
    rad = 9 * 2**15 + (np.abs(U).sum() << (15 - shifts)) + 1
    kappa = (codes @ U) << (16 - shifts)
    full = np.zeros(len(v), dtype="f8")
    for i in range(64):
        full += q[i] * v[:, i]
    margin = (rad - np.abs(full * 2**30 - kappa)) / 2**30
    assert np.min(margin) >= 0 and np.min(margin) == out["minimumSlack"]
    assert np.sum(kappa + rad >= np.max(kappa - rad)) == out["possible"]
    assert top(kappa / 2**30) == out["approximate"]
    assert top(full) == out["certified"] == out["exhaustive"]
    return float(margin.min())


def check_probes(folder, report, v, shifts, codes):
    from PIL import Image

    alpha = np.fromfile(folder / "atlas", dtype="u1").reshape(-1, 256)
    native = np.unpackbits(alpha[: min(129, len(v))], axis=1).reshape(-1, 1024, 2) @ np.array(
        [170, 85], dtype="u1"
    )
    queries = []
    for i, level in enumerate(native):
        rgba = np.repeat(level[:, None], 4, axis=1)
        rgba[:, 3] = 255
        if i % 3 == 1:
            rgba[np.arange(1024) * i % 19 == 1, 3] = 23
        if i % 3 == 2:
            y, x = np.divmod(np.arange(1024), 32)
            rgba[np.abs(x + y - 31) <= 1, 3] = 0
        queries.append(Glyph(32, 32, rgba.tobytes()))
    with Image.open(MARK) as im:
        queries.append(Glyph.from_image(im.convert("RGBA")))
    rows = report["returns"]
    slacks = []
    for i, (g, r) in enumerate(zip(queries, rows, strict=True)):
        assert i == r["i"] and digest(g.rgba) == r["original"] and digest(mask(g)) == r["mask"]
        assert r["query"] == np.asarray(r["query"], dtype="f4").tolist()
        slacks.append(verify_query(v, shifts, codes, r))
    assert rows[-1]["original"] not in {digest(g.rgba) for g in queries[:-1]}
    return dict(
        probes=len(rows),
        exact_renders=sum(j % 3 == 0 for j in range(len(native))),
        faded=sum(j % 3 == 1 for j in range(len(native))),
        dropout=sum(j % 3 == 2 for j in range(len(native))),
        external=SIGNED,
        intervals=len(rows) * len(v),
        minimum_slack=min(slacks),
        maximum_candidates=max(r["possible"] for r in rows),
        actual_checks=sum(r["checked"] for r in rows),
        changed_approximate_winners=sum(
            r["approximate"]["slot"] != r["certified"]["slot"] for r in rows
        ),
        full_ties=sum(r["certified"]["ties"] > 1 for r in rows),
    )


def verify(folder, reference, source):
    limit = len(reference)
    given = np.fromfile(folder / "dense", dtype="<f4").reshape(limit, 64).astype("f8")
    norm = np.linalg.norm(given, axis=1)
    assert np.max(abs(norm - 1)) < 1e-5 and np.max(np.sum(np.abs(given), axis=1)) < 8.5
    reference_masks = b"".join(map(mask, reference))
    assert reference_masks == (folder / "masks").read_bytes() and len(reference_masks) == 1024 * limit
    sh = scales(given)
    codes = quantize(given * (1 << sh[:, None]))
    assert np.max(np.abs(codes)) <= 127
    assert sh.astype("u1").tobytes() == (folder / "scales").read_bytes()
    assert codes.astype("i1").tobytes() == (folder / "descriptors").read_bytes()
    diff = np.abs(given - source.astype("f8"))
    maximum = float(np.max(diff))
    l2 = float(np.max(np.linalg.norm(diff, axis=1)))
    report = read(folder / "verification.json")
    probes = check_probes(folder, report, given, sh, codes)
    report.pop("returns")
    return dict(
        inputs=limit,
        mask_pixels=len(reference_masks),
        mask_differences=0,
        descriptor_count=given.size,
        desktop_coordinate_max=maximum,
        desktop_l2_max=l2,
        desktop_coordinate_mean=float(diff.mean()),
        norm_deviation=float(np.max(abs(norm - 1))),
        desktop_coordinate_exact=int(np.sum(diff == 0)),
        encoder_regeneration_exact=limit,
        shifts={str(k): int(v) for k, v in sorted(Counter(sh).items())},
        distinct_masks=len(
            set(reference_masks[i : i + 1024] for i in range(0, len(reference_masks), 1024))
        ),
        distinct_vectors=len({v.tobytes() for v in given}),
        probes=probes,
        node=report,
    )


def checks(folder):
    return {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}


def immutable(pin):
    if not pin or sha(INDEX) != pin:
        raise ValueError("Missing independent register digest")
    d = read(INDEX)
    assert d["qualified"] and d["bindings"] == binding() and d["private"] == checks(BANK)
    assert d["storage"] == payment(BANK)
    return d


def smoke(folder, limit=131):
    """Exercise the two code paths and numerical recount on a small real font slice."""
    prepare(folder, limit)
    a = np.fromfile(folder / "atlas", dtype="u1").reshape(-1, 256)[:limit]
    levels = np.unpackbits(a, axis=1).reshape(-1, 1024, 2) @ np.array([170, 85], dtype="u1")
    cells = []
    for x in levels:
        px = np.repeat(x[:, None], 4, axis=1)
        px[:, 3] = 255
        cells.append(Glyph(32, 32, px.tobytes()))
    with torch.inference_mode():
        values = torch.tensor(
            np.frombuffer(b"".join(map(mask, cells)), dtype="u1").reshape(-1, 32, 32),
            dtype=torch.float32,
        )
        ref = lib.encoder()(values / 255).numpy()
    return verify(folder, cells, ref)


def main():
    t = perf_counter()
    cgroup = bounds(8, False)
    if INDEX.exists() or BANK.exists():
        raise FileExistsError("Keep the first complete register")
    begin = binding()
    prepare(BANK)
    reference = optics.press()
    locations, vec = registry._decode(lib.INDEX.read_bytes(), reference)
    assert len(reference) == N and locations == tuple(range(N))
    for g in reference.cells:
        assert g.width == 32 and g.height == 32
    with Image.open(MARK) as im:
        other = Glyph.from_image(im.convert("RGBA"))
    assert all(g.rgba != other.rgba for g in reference.cells)
    print("Comparing", N, "original glyphs", flush=True)
    detail = verify(BANK, reference.cells, vec.cpu().numpy())
    private = checks(BANK)
    budget = payment(BANK)
    assert begin == binding()
    qualified = (
        budget["packed_index"] <= 2000000
        and budget["raw"] <= 3000000
        and budget["with_script"] <= 3000000
    )
    doc = dict(
        schema="optical-register-1",
        qualified=qualified,
        bindings=begin,
        private=private,
        press_fingerprint=reference.fingerprint,
        checks=detail,
        storage=budget,
        resource=receipt(cgroup, t),
        resource_scope="cpu_seconds is the Python parent; wall and memory cover all child processes",
        cgroup_cpu=dict(line.split() for line in (cgroup / "cpu.stat").read_text().splitlines()),
    )
    write(INDEX, doc)
    print("REGISTER", qualified, sha(INDEX), flush=True)


if __name__ == "__main__":
    main()
