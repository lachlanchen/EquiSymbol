"""Build a local, offline inspection of the first two registered readers.

Reuse the original browser kernel for ordinary reads. Additional entry
points expose the 64-dimensional states and masked prediction head.
"""

import argparse
import base64
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from safetensors.numpy import load_file
from . import build_pocket as base
from .build_pocket import ROOT, HOME, replace1, digest, require

MODELS = ROOT / "models/glyph-stream/prediction"
PIN = "272a5581f443a9e8096315ebd931e0d00eac2993694f74440727f534e28743e0"
FILES = ("effect.cpp", "effect.js", "effect_ui.js", "effect.css", "effect.html")
HERE = ROOT / "evidence/stream-v1/jepa/inspect"


def kernel():
    reader, plane = base.portable()
    # Put both modes in the same kernel so changes to the representation
    # cannot silently give the probe and ordinary reader different weights.
    driver = (HOME / "portable.cpp").read_text()
    extension = (HOME / "effect.cpp").read_text()
    decl, run = extension.split("// The caller reuses")
    driver = replace1(driver, '#include "reader.inc"', decl + '\n#include "reader.inc"')
    driver += "\n// The caller reuses" + run
    reader = replace1(
        reader,
        "View source = b + 32 * ids[i];",
        """View source = (representation == 2 && i >= q && covered[i-q])
                         ? aux : b + 32 * ids[i];""",
    )
    reader = replace1(
        reader,
        "norm<64>(a, a, p, w.norm, w.nb);",
        """if (representation != 0) return;
        norm<64>(a, a, p, w.norm, w.nb);""",
    )
    reader = replace1(
        reader,
        "area->vote(w, out, n - q);",
        """
    const int p = n - q;
    if (representation == 1) {
        ops::memcpy(out, area->a, p*64*4);
    } else if (representation == 2) {
        View head = aux+32;
        norm<64>(area->a,area->a,p,head,head+64);
        head+=128;
        mul(area->a,head,area->temp,p,64,128);
        head+=64*128;
        gelu<128>(area->temp,p,head);
        head+=128;
        mul(area->temp,head,out,p,128,64);
        head+=128*64;
        for(int i=0; i<p; ++i) add(out+i*64,head,64);
    } else {
        area->vote(w, out, p);
    }""",
    )
    with TemporaryDirectory() as path:
        tmp = Path(path)
        (tmp / "reader.inc").write_text(reader)
        (tmp / "thumbnail.inc").write_text(plane)
        (tmp / "inference.cpp").write_text(driver)
        flags = "--target=wasm32 -msimd128 -mbulk-memory -O3 -ffreestanding -nostdlib -fno-exceptions -fno-rtti -ffp-contract=off -fno-math-errno -fno-trapping-math -std=c++17 -Wall -Werror".split()
        subprocess.run(["clang++", *flags, "-c", "inference.cpp", "-o", "kernel.o"], cwd=tmp, check=True)
        exports = "dimensions location thumbnail infer scan hook".split()
        size = 8 * 1024 * 1024
        subprocess.run(
            [
                *base.linker(),
                "kernel.o",
                "--no-entry",
                "--export-memory",
                *(f"--export={k}" for k in exports),
                "-z",
                "stack-size=131072",
                f"--initial-memory={size}",
                f"--max-memory={size}",
                "--strip-all",
                "-o",
                "kernel.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "kernel.wasm").read_bytes()


def pack(binary, name="effect"):
    entry = json.loads(require(MODELS / "models.json", PIN))["models"][name]
    path = MODELS / entry["file"]
    require(path, entry["weights"])
    full = load_file(str(path))
    reader = {k: v for k, v in full.items() if not k.startswith("predict.")}
    head = {k[8:]: v for k, v in full.items() if k.startswith("predict.")}
    params = base.assets(binary, reader, "f32")
    pieces = [reader["field.special.weight"][2]]
    for ix, n, k in [(0, 64, 0), (1, 128, 64), (3, 64, 128)]:
        w = head.pop(f"{ix}.weight")
        b = head.pop(f"{ix}.bias")
        if b.shape != (n,) or w.shape != ((n, k) if k else (n,)):
            raise ValueError("Invalid layer")
        pieces.extend([w.reshape(-1, 16, k).transpose(0, 2, 1) if k else w, b])
    raw = np.concatenate([f.ravel() for f in pieces])
    if head or raw.shape != (16736,) or not np.isfinite(raw).all():
        raise ValueError("Invalid predictor state")
    data = raw.astype("<f4").tobytes()
    return dict(
        params,
        fit=entry["fit"],
        checkpoint=entry["weights"],
        name=name,
        head=base64.b64encode(data).decode("ascii"),
        head_sha256=digest(data),
        head_bytes=len(data),
        predictor_parameters=16704,
    )


def engine():
    code = (HOME / "core.js").read_text()
    code = replace1(
        code,
        "function score(obs, diagnostics = false) {",
        (HOME / "effect.js").read_text() + "\nfunction score(obs, diagnostics = false) {",
    )
    return replace1(code, "      score,\n", "      score, inspect,\n")


SAMPLES = {
    "ferry": ["When does the ferry leave?", "The ferry leaves at noon."],
    "river": ["小李从哪里出发？", "春天，小李从武汉乘船到上海。"],
    "traditional": [
        "誰把第一張照片放進了相冊？",
        "林老師在湖邊拍了三張照片。回到學校以後，小周把第一張照片放進了相冊，小李把另外兩張貼在牆上。",
    ],
}


def ui():
    code = (HOME / "reader.js").read_text()
    code = (
        code[: code.index('    el("swap").hidden')] + "  }\n" + code[code.index("  function warn(e)") :]
    )
    code = code[: code.index('  el("swap").onclick')] + code[code.index("  for (const key of demos)") :]
    code = (
        code[: code.index("    engine = await PocketEngine.restore(data)")]
        + "    await prepare(data);\n"
        + code[code.index("    ready = true;") :]
    )
    code = replace1(
        code,
        'const demos = ["story", "chinese", "orbit"];',
        "Object.assign(sample,"
        + json.dumps(SAMPLES, ensure_ascii=False)
        + ");\n  const demos=Object.keys(sample);",
    )
    code = replace1(code, 'en ? "story" : "chinese"', 'en ? "ferry" : "river"')
    code = replace1(
        code,
        "function localize() {",
        (HOME / "ilm_api.js").read_text()
        + "\n"
        + (HOME / "effect_ui.js").read_text()
        + "\nfunction localize() {",
    )
    code = replace1(
        code,
        't("EquiSymbol · 视觉阅读器", "EquiSymbol · Visual reader")',
        't("ILM · 视觉预测", "ILM · Predictive reading")',
    )
    code = replace1(code, "function empty() {", "function empty() {\n    hideProbe();")
    code = replace1(
        code, "document.body.dataset.complete =", "showProbe();\n    document.body.dataset.complete ="
    )
    return replace1(code, 'endsWith("/reader.html")', 'endsWith("/ilm.html")')


def page(bundle):
    raw = base.page(bundle).decode()
    css = (HOME / "effect.css").read_text()
    js = engine() + "\n" + ui()
    if "</style" in css.lower() or "</script" in js.lower():
        raise ValueError("Bad tag")
    raw = replace1(raw, (HOME / "core.js").read_text(), engine())
    raw = replace1(raw, (HOME / "reader.js").read_text(), ui())
    raw = replace1(raw, "</style>", css + "\n</style>")
    raw = replace1(
        raw,
        '<button id="swap" data-zh="互换人名" data-en="Swap names"></button>',
        '<select id="variant" aria-label="Model / 模型" disabled><option value="effect" data-en="Effect" data-zh="预测训练"></option><option value="detached" data-en="Detached control" data-zh="对照训练"></option></select>',
    )
    raw = replace1(
        raw,
        '<section class="card streams">',
        (HOME / "effect.html").read_text() + '\n<section class="card streams">',
    )
    raw = replace1(
        raw,
        '<strong>EquiSymbol</strong><span class="brandname" data-zh="视觉阅读器" data-en="Visual reader">',
        '<strong>ILM</strong><span class="brandname" data-zh="EquiSymbol · 视觉预测" data-en="EquiSymbol · Predictive reading">',
    )
    raw = replace1(
        raw,
        '<button id="story"',
        '<button id="river" data-zh="乘船" data-en="River"></button><button id="ferry" data-en="Ferry" data-zh="渡船"></button><button id="traditional" data-zh="繁體" data-en="繁體"></button><button id="story"',
    )
    raw = replace1(raw, "381,666</span>", "381,666 + 16,704</span>")
    raw = replace1(raw, "EquiSymbol-Reader.html", "EquiSymbol-ILM.html")
    return replace1(raw, 'href="./reader.html"', 'href="./ilm.html"').encode()


def build():
    data = {}
    binary = kernel()
    out = {}
    for k in ("effect", "detached"):
        row = pack(binary, k)
        raw = row.pop("kernel")
        if data and data["kernel"] != raw:
            raise ValueError
        data["kernel"] = raw
        out[k] = row
    data["variants"] = out
    html = page(data)
    files = [
        *[(HOME.parent / f) for f in base.PINS],
        *[(HOME / f) for f in base.FILES + FILES + ("ilm_api.js",)],
        base.VOCAB,
        Path(__file__),
        Path(base.__file__),
        MODELS / "models.json",
    ]
    report = dict(
        bytes=len(html),
        sha256=digest(html),
        inputs={str(f.resolve().relative_to(ROOT)): digest(f.read_bytes()) for f in files},
        variants={
            k: {a: b for a, b in row.items() if a not in ("data", "head", "regions")}
            for k, row in out.items()
        },
    )
    return html, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "docs/ilm.html")
    p.add_argument("--receipt", type=Path, default=HERE / "edition.json")
    args = p.parse_args()
    html, report = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(html)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")
    print(len(html), digest(html), digest(args.receipt.read_bytes()))


if __name__ == "__main__":
    main()
