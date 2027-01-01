"""One optional camera file. The authenticated vocabulary and language body are reused."""

from hashlib import sha256
from io import BytesIO
import gzip
import json
from struct import pack, unpack_from

import torch

from equisymbol import visual_grid as g
from equisymbol.open_reading import bundle as original
from equisymbol.open_reading.pack import Writer, fold, display_order
from . import build
from .build import HERE, base

DELTA = "script-forms.eqx"
ENGINE = "forms-worker.js"
SOURCES = [HERE / "bundle.py", HERE / "layer.js", *build.SOURCES, *original.SOURCES]


def js():
    # Keep the browser's signed v1 source unchanged.
    text = original.js().decode()
    for key, value in (
        (
            "function openReader(payload, expected)",
            "function openReader(payload, expected, layer=null, pin=null, camera=true)",
        ),
        (
            "function createBook(kernel, wire)",
            "function createBook(kernel, wire, lang, mapped)",
        ),
        (
            "function locate(page, question) {\n    if (!page",
            "function locate(page, question, mapping=!!mapped) {\n    if (!page",
        ),
        (
            "    if (\n      page.keys.every",
            """    // The interval indexes the original surfaces. Share keys only for the reader.
    const table = mapping ? mapped : lang;
    const shape = (keys) => table ? keys.map(i=>table[i]) : keys;
    const pageKeys=shape(page.keys), queryKeys=shape(question.keys);
    if (
      pageKeys.every""",
        ),
        ("question.keys.every", "queryKeys.every"),
        (
            "kernel.locate(page.keys, question.keys)",
            "kernel.locate(pageKeys, queryKeys)",
        ),
        (
            """  const kernel = readerKernels(wasm, spec, coefficients);
  const wire = glyphPackets(spec, atlas);
  const book = createBook(kernel, wire);""",
            """  const first={spec,wasm,coefficients};
  const x=layer?await addForms(first,expected,layer,pin,camera,decoder,digest):first;
  const kernel = readerKernels(x.wasm,x.spec,x.coefficients);
  const wire = glyphPackets(x.spec, atlas);
  const book = createBook(kernel, wire,x.lang,x.mapped);""",
        ),
    ):
        text = base.substitute(text, key, value)
    return ((HERE / "layer.js").read_text() + "\n" + text).encode()


def hashof(b):
    return sha256(b).hexdigest()


def body(spec, payload):
    if len(payload) != spec["size"] or hashof(payload) != spec["sha"]:
        raise ValueError("Incorrect base reader")
    x = gzip.decompress(payload)
    magic, n, m, k, w = unpack_from("<8sIIII", x)
    if magic != b"EQBOOK01" or len(x) != spec["raw"] or 24 + n + m + k + w != len(x):
        raise ValueError("Invalid reader header")
    cfg = json.loads(x[24 : 24 + n])
    weights = memoryview(x)[-w:]
    if w != cfg["weightBytes"] or hashof(weights) != cfg["weightSha"]:
        raise ValueError("Reader weight mismatch")
    old = sum(size for index, size, _ in cfg["tensors"] if index < 100)
    return cfg, hashof(weights[old:]), old


def addresses(forms, cfg):
    keys, orig = display_order(forms.grid)
    alphabet = "".join(forms.grid.keys[k] if k else "\ufffc" for k in keys)
    if cfg["alphabet"] != alphabet or cfg["frame"] != orig:
        raise ValueError("Different base alphabet")
    fresh = sorted(forms.new.values(), key=forms.codes.__getitem__)
    codes = forms.codes
    extra = [codes[t] for t in fresh]
    order = {v: i for i, v in enumerate([*alphabet, *fresh])}
    maps = [[order[k], order[parent]] for k, parent in sorted(forms.aliases.items())]
    if not set(fresh) <= set(cfg["tiles"]) or len(order) != len(codes) + 1:
        raise ValueError("Missing or ambiguous printed forms")
    return dict(forms=fresh, borrowed=extra, aliases=maps)


@torch.inference_mode()
def encode(eye, forms, payload, spec, notice):
    eye = eye.cpu().eval()
    if eye.refine.split.tolist() != forms.split:
        raise ValueError("Wrong conditional membership in camera")
    cfg, digest, old = body(spec, payload)
    tape = Writer()
    tape.eye(eye)
    weight, bias = fold(eye.refine)
    fork = eye.refine.style
    # The SIMD matrix routine consumes blocks of sixteen rows.
    tape.matrix(
        torch.cat([weight, fork.weight, weight.new_zeros((15, 192))]).numpy(),
        torch.cat([bias, fork.bias, bias.new_zeros(15)]).numpy(),
    )
    weights = tape.stream.getvalue()
    if tape.slot != cfg["eyeEnd"] or len(weights) != old + 16 * (192 * 2 + 4):
        raise ValueError("Changed camera layout")
    lang = [(i, n, h) for i, n, h in cfg["tensors"] if i >= 100]
    arena = tape.ram + sum((n * (1 + h) + 15) // 16 * 16 for _, n, h in lang)
    if arena > 116 << 20:
        raise ValueError("Reader exceeds the inference arena")
    binary = build.compile_wasm(forms.split)
    extra = addresses(forms, cfg)
    body_info = dict(
        base=spec["sha"],
        body=cfg["weightSha"],
        language=digest,
        weightSha=hashof(weights),
        eyeEnd=tape.slot,
        tensors=tape.tensors,
        **extra,
        credit=notice,
    )
    config = json.dumps(
        body_info,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    config += b" " * (-(len(binary) + len(config)) % 4)
    out = BytesIO()
    with gzip.GzipFile(
        filename="", fileobj=out, mode="wb", mtime=0, compresslevel=6
    ) as writer:
        writer.write(
            pack("<8sIIII", b"EQFORK01", len(config), len(binary), len(weights), 0)
        )
        for part in (config, binary, weights):
            writer.write(part)
    data = out.getvalue()
    return (
        data,
        dict(
            size=len(data),
            sha=hashof(data),
            raw=24 + len(config) + len(binary) + len(weights),
        ),
        dict(
            program=len(binary),
            wasm=hashof(binary),
            metadata=len(config),
            coefficients=len(weights),
            original_coefficients=old,
            engine=hashof(js()),
            arena=arena,
            original_arena=cfg["arena"],
            language=digest,
            alphabet=len(forms.codes),
            grid=g.N,
            new=len(extra["forms"]),
            aliases=len(extra["aliases"]),
        ),
    )
