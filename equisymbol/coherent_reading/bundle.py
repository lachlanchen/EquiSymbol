"""Compile reading, script handling and passage support into a single kernel.

The visual grid is with the original base file. The extra payload contains
only the replacement camera, the new tensors, indexes and the executable.
"""

from base64 import b64encode
from hashlib import sha256
import gzip
import json
from pathlib import Path
from struct import pack, unpack_from

from equisymbol.evidence_pass import build as confidence
from equisymbol.script_twins import build as camera
from equisymbol.slanted_print import bundle as geometry

HERE = Path(__file__).resolve().parent
PATCH = HERE / "join.js"
BASE = HERE.parent / "open_reading"
CLIENT = BASE / "local.cjs"
SOURCES = [
    HERE / "bundle.py",
    PATCH,
    CLIENT,
    *camera.SOURCES,
    *confidence.SOURCES,
    *geometry.SOURCE,
    geometry.PART,
    geometry.HERE / "bundle.py",
]


def digest(x):
    return sha256(x).hexdigest()


def parts(blob, spec, label):
    if (len(blob), digest(blob)) != (spec["size"], spec["sha"]):
        raise ValueError("Incorrect input package")
    raw = gzip.decompress(blob)
    magic, a, b, c, d = unpack_from("<8sIIII", raw)
    if magic != label or len(raw) != spec["raw"]:
        raise ValueError("Corrupted visual program")
    meta = json.loads(raw[24 : 24 + a])
    prog = raw[24 + a : 24 + a + b]
    if label == b"EQBOOK01":
        assert len(raw) == 24 + a + b + c + d
        weights = raw[-d:]
    else:
        assert len(raw) == 24 + a + b + c and d == int(label == b"EQSURE01")
        weights = raw[-c:]
    return meta, prog, weights


def join(base, forms, answer):
    cfg, prev, org = parts(*base, b"EQBOOK01")
    x, _, lens = parts(*forms, b"EQFORK01")
    a, _, tail = parts(*answer, b"EQSURE01")
    assert (
        x["base"] == base[1]["sha"] == a["base"]
        and x["body"] == a["coefficients"] == cfg["weightSha"] == digest(org)
        and digest(prev) == a["baseProgram"]
        and digest(lens) == x["weightSha"]
        and digest(tail) == a["weights"]
    )
    old = sum(z[1] for z in cfg["tensors"] if z[0] < 100)
    middle = org[old:]
    assert digest(middle) == x["language"] and x["eyeEnd"] == cfg["eyeEnd"]
    tensors = x["tensors"] + [z for z in cfg["tensors"] if z[0] >= 100] + a["tensors"]
    assert len({v[0] for v in tensors}) == len(tensors)
    assert [v[0] for v in a["tensors"]] == list(range(320, 386)) and a["last"] == 386
    assert len(x["borrowed"]) == len(set(x["borrowed"])) == len(x["forms"]) == 1834
    assert len(set(cfg["alphabet"]) | set(x["forms"])) == 10121
    assert len(cfg["frame"]) == 8288
    split = [False] * 8192
    for code in x["borrowed"]:
        assert 8288 <= code < 8288 + 8192
        split[code - 8288] = True
    wasm = confidence.compile_wasm(camera.source(split))
    total = lens + middle + tail
    assert len(total) == sum(y[1] for y in tensors)
    arena = sum((n * (h + 1) + 15) // 16 * 16 for _, n, h in tensors)
    if arena > 116 << 20:
        raise ValueError("Visual model exceeds parameter arena")
    info = dict(
        raw=digest(org),
        before=digest(prev),
        end=a["last"],
        tensors=tensors,
        language=digest(middle),
        old=old,
        weights=digest(total),
        arena=arena,
        compiled=digest(wasm),
        **{k: x[k] for k in ("forms", "borrowed", "aliases")},
    )
    meta = json.dumps(
        info, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    blob = (
        pack("<8sIIII", b"EQLINK01", len(meta), len(wasm), len(lens), len(tail))
        + meta
        + wasm
        + lens
        + tail
    )
    zipped = gzip.compress(blob, compresslevel=6, mtime=0)
    assert len(blob) < 16 << 20
    spec = dict(
        sha=digest(zipped), size=len(zipped), raw=len(blob), base=base[1]["sha"]
    )
    sizes = dict(
        previous_camera=old,
        shared=len(middle),
        camera=len(lens),
        support=len(tail),
        arena=arena,
        current=len(total),
        current_sha=info["weights"],
        program=len(wasm),
        wasm=info["compiled"],
        shared_sha=digest(middle),
        base=len(base[0]),
        patch=len(zipped),
        combined=len(base[0]) + len(zipped),
    )
    return zipped, spec, sizes


def editor(blob, spec, apply_angles):
    # Keep an exact copy of the common worker in every interface.
    if digest(blob) != spec["sha"] or len(blob) != spec["size"]:
        raise ValueError("Wrong kernel")
    payload = json.dumps(
        {**spec, "bytes": b64encode(blob).decode("ascii")}, separators=(",", ":")
    )
    body = geometry.js().decode() if apply_angles else geometry.base()
    for old, new in (
        (
            "function createBook(kernel, wire)",
            "function createBook(kernel, wire, mapped)",
        ),
        (
            "    if (\n      page.keys.every",
            "    const P=page.keys.map(i=>mapped[i]), Q=question.keys.map(i=>mapped[i]);\n    if (\n      P.every",
        ),
        ("question.keys.every", "Q.every"),
        ("kernel.locate(page.keys, question.keys)", "kernel.locate(P,Q)"),
        (
            "    return { first, end, logMass, runs: points[2] };",
            """    if(out[4]!==spec.supportEnd||!Number.isFinite(out[3]))fail("Invalid support score");
    return {first,end,logMass,runs:points[2],support:out[3]};""",
        ),
        (
            """  const kernel = readerKernels(wasm, spec, coefficients);
  const wire = glyphPackets(spec, atlas);
  const book = createBook(kernel, wire);""",
            """  const {kernel,layout,mapped}=await completeReader(expected,loadUpdate(),spec,wasm,coefficients,digest,decoder);
  const wire=glyphPackets(layout,atlas);
  const book=createBook(kernel,wire,mapped);""",
        ),
    ):
        body = geometry.one(body, old, new)
    return (
        "function loadUpdate(){return "
        + payload
        + "}\n"
        + PATCH.read_text()
        + "\n"
        + body
    ).encode()


def local():
    code = CLIENT.read_text()
    for old, new in (
        (
            "        runs,\n        answer: section,",
            "        runs, support,\n        answer: section,",
        ),
        ("        runs,\n        eqr:", "        runs, support,\n        eqr:"),
    ):
        code = geometry.one(code, old, new)
    return code.encode()
