"""Only ship one copy of the optical and language coefficients."""

from hashlib import sha256
import gzip
import json
from struct import pack

import torch

from equisymbol.portable_lines.pack import Tape
from equisymbol.open_reading import bundle as original
from equisymbol.open_reading.build import substitute
from . import build

HERE = build.HERE
DELTA = "support.eqx"
WORKER = "assess.js"
SOURCES = [HERE / "attach.js", HERE / "bundle.py", *build.SOURCES, *original.SOURCES]


def js():
    text = original.js().decode()
    for key, value in (
        (
            "function openReader(payload, expected)",
            "function openReader(payload, expected, update=null, pin=null)",
        ),
        (
            "  const kernel = readerKernels(wasm, spec, coefficients);",
            """  const first={spec,wasm,coefficients};
  const x=update?await attachEvidence(first,expected,update,pin,decoder,digest):first;
  const kernel=readerKernels(x.wasm,x.spec,x.coefficients);""",
        ),
        (
            "    return { first, end, logMass, runs: points[2] };",
            """    const result = { first, end, logMass, runs: points[2] };
    if (spec.supportEnd) {
      if (out[4] !== spec.supportEnd || !Number.isFinite(out[3])) fail("Invalid support logit.");
      result.support=out[3];
    }
    return result;""",
        ),
    ):
        text = substitute(text, key, value)
    return ((HERE / "attach.js").read_text() + "\n" + text).encode()


def hashof(b):
    return sha256(b).hexdigest()


@torch.inference_mode()
def encode(model, base, notice, *, baseline=None):
    data = Tape()
    data.slot = 320
    model = model.cpu().eval()
    for step in model.steps:
        for sub in (step.qkv, step.out, step.up, step.down):
            data.linear(sub.left)
            data.linear(sub.right)
    data.head(model.head, 1)
    parts = base["parts"]
    assert data.slot == 386 and data.ram + parts["arena"] <= 116 << 20
    weights = data.stream.getvalue()
    wasm = build.compile_wasm(baseline=baseline)
    meta = dict(
        base=base["model"]["sha"],
        baseProgram=parts["wasm"],
        coefficients=parts["weights"],
        wasm=hashof(wasm),
        weights=hashof(weights),
        last=data.slot,
        tensors=data.tensors,
        credit=notice,
    )
    config = json.dumps(
        meta, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    config += b" " * (-(len(config) + len(wasm)) % 4)
    blob = (
        pack("<8sIIII", b"EQSURE01", len(config), len(wasm), len(weights), 1)
        + config
        + wasm
        + weights
    )
    raw = gzip.compress(blob, mtime=0, compresslevel=6)
    assert len(blob) < 3000000 and len(raw) < 3000000
    return (
        raw,
        dict(sha=hashof(raw), size=len(raw), raw=len(blob)),
        dict(
            wasm=hashof(wasm),
            program=len(wasm),
            weights=hashof(weights),
            coefficients=len(weights),
            arena=data.ram + parts["arena"],
            new_ram=data.ram,
            engine=hashof(js()),
        ),
    )
