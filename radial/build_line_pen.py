"""A second offline edition of the writer with a learned line camera.

The detector is an independent payload. The committed pen and press are
never rebuilt or modified while adding the line model.
"""

from __future__ import annotations

import base64
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from equisymbol.vision import PREDICT
from equisymbol.code import CHECKS, _inverse
from . import build_web_pen as web
from .ilm import line_net

MEMORY = 4 * 1024 * 1024
PROTOCOL = "6b74778ef9a9bff0b87622807008266c7e0cf9c1834e64cc20308ae629012819"


def parameters(net):
    if net.training or net.flat:
        raise ValueError("Restore Predict in evaluation mode")
    offset = 0
    seen = set()
    blocks = []
    chunks = []

    def add(t):
        nonlocal offset
        if t is None:
            return "nullptr"
        a = t.detach().cpu().numpy()
        if a.dtype != np.float32 or not a.size or not np.isfinite(a).all():
            raise ValueError("Require finite float32")
        place = f"params+{offset}"
        chunks.append(a.astype("<f4", copy=False).tobytes(order="C"))
        offset += a.size
        return place

    def register(conv, bn=None):
        w = conv.weight
        seen.add(id(w))
        if w.ndim == 4:
            if conv.groups != 1 or conv.dilation != (1, 1):
                raise ValueError("Unexpected filter")
            w = w.permute(2, 3, 1, 0)
        else:
            w = w.T
        if bn is None:
            scale = None
            shift = conv.bias
            seen.add(id(shift))
        else:
            assert conv.bias is None
            scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
            shift = bn.bias - bn.running_mean * scale
            seen.update((id(bn.bias), id(bn.weight)))
        blocks.append("{" + ",".join(map(add, (w, scale, shift))) + "}")

    for layer in list(net.body)[:5]:
        register(layer[0], layer[1])
    for ctx in list(net.body)[5:]:
        for layer in ctx.f:
            register(layer[0], layer[1])
    register(net.locate[0][0], net.locate[0][1])
    for head in (net.locate[-1], net.select[0], net.select[-1]):
        register(head)
    if (
        len(blocks) != 15
        or seen != set(map(id, net.parameters()))
        or offset != line_net.encoder_parameters(net)["total"]
    ):
        raise ValueError("Detector accounting")
    header = (
        f"alignas(64) float params[{offset}];\nconstexpr Filter conv[]={{" + ",".join(blocks) + "};\n"
    )
    return header, b"".join(chunks)


def kernel(header):
    flags = (
        "--target=wasm32 -msimd128 -mbulk-memory -O3 -ffreestanding -nostdlib "
        "-fno-exceptions -fno-rtti -ffp-contract=off -fno-math-errno -fno-trapping-math "
        "-std=c++17 -Wall -Werror"
    ).split()
    # Share the writer's vector SiLU, including its range and rounding.
    core = (web.HOME / "pen.cpp").read_text()
    body = core[core.index("inline V silu(") : core.index("inline float gelu(")]
    with TemporaryDirectory() as path:
        tmp = Path(path)
        (tmp / "line-weights.inc").write_text(header)
        (tmp / "line-activation.inc").write_text(
            "using I = int __attribute__((ext_vector_type(4)));\n" + body
        )
        subprocess.run(
            ["clang++", *flags, "-I", tmp, "-c", web.HOME / "line_scan.cpp", "-o", "line.o"],
            cwd=tmp,
            check=True,
        )
        subprocess.run(
            [
                *web.linker(),
                "line.o",
                "--no-entry",
                "--strip-all",
                "--export-memory",
                "--export=tensor",
                "--export=locate",
                f"--initial-memory={MEMORY}",
                f"--max-memory={MEMORY}",
                "-o",
                "line.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "line.wasm").read_bytes()


def line_files(net=None):
    if net is None:
        net = line_net.load(*PREDICT)
    header, weights = parameters(net)
    forms = np.stack(_inverse).astype(np.uint8)
    assert forms.shape == (6, 4, 4)
    pairs = np.asarray(CHECKS, dtype=np.uint8)
    return dict(wasm=kernel(header), weights=weights, checks=pairs.tobytes() + forms.tobytes())


STATIC = (
    "line_scan.cpp",
    "line_scan.js",
    "line_reader.js",
    "line_bridge.js",
    "line_panel.css",
    "line_panel.html",
    "line_panel.js",
    "line_samples.js",
    "line_hill.png",
    "line_noon.png",
)
DETECTOR = "bb30b4bd7f6430140f80a38be85be67512ab6cb91c62b8812e13ba6f767f88ab"


def install(plain: bytes, spec: dict) -> bytes:
    """Attach one page reader. Reject incompatible worker and UI sources."""
    from equisymbol.revise import _bundle, _span

    start, end, _ = _span(plain, b"data")
    chunk = plain[start:end]
    # Keep the large pen model out of the individual template rewrites.
    marker = "/*LINE_EDITION_BASE*/"
    if marker.encode() in plain:
        raise ValueError("Incompatible template")
    body = plain[:start].decode("utf8") + marker + plain[end:].decode("utf8")

    def add(before, after):
        nonlocal body
        if body.count(before) != 1:
            raise ValueError("Wrong number of matches in writer scaffold", before[:42])
        body = body.replace(before, after)

    def read(file):
        s = (web.HOME / file).read_text(encoding="utf8")
        if any(tag in s.lower() for tag in ("</script", "</style")) or marker in s:
            raise ValueError("Unexpected inline end")
        return s

    sheets = {
        name: base64.b64encode((web.HOME / f"line_{name}.png").read_bytes()).decode("ascii")
        for name in ("hill", "noon")
    }
    before = '<label class="check"><input type="checkbox" id="whole">'
    add(
        before,
        """<div class="examples"><span data-i="scanEg">Print samples</span>
      <button data-scan-file="hill" data-i="scanHill">Chinese to English</button>
      <button data-scan-file="noon" data-i="scanNoon">English to Chinese</button></div>
    """
        + before,
    )
    add("  translate();\n  const key =", read("line_samples.js") + "\n  translate();\n  const key =")
    add(
        'example(Object.hasOwn(examples, key) ? key : "picture");',
        'if (!paperSamples.use(options.get("print"))) example(Object.hasOwn(examples, key) ? key : "picture");',
    )
    add(
        "Give the model a line of print. Inspect every mark it writes or copies.",
        "Read a printed page. Compare its original marks with the glyphs the model uses and writes.",
    )
    add(
        "给模型一行字，查看它画出的笔迹和从原图中选取的字形。",
        "读一页印刷文字，对照原图查看模型读入和写出的字形。",
    )
    add("</style>", read("line_panel.css") + "\n</style>")
    add(
        "<title>EquiSymbol · Visual writer</title>",
        "<title>EquiSymbol · Page reader and visual writer</title>",
    )
    before = '<div class="strip-head"><span data-i="stream">'
    add(before, read("line_panel.html") + before)
    add(
        "const translations = {",
        """const translations = {
    scanMode:"页面读取方式",scanEg:"示例图片", scanHill:"汉译英",scanNoon:"英译汉",scanLines:"印刷 · 保留换行",scanFlat:"印刷 · 连续",
    scanCuts:"原图切片",scanBasic:"只看间距",""",
    )
    add(
        "const PenEngine = (() => {",
        read("line_scan.js") + "\n" + read("line_reader.js") + "\nconst PenEngine = (() => {",
    )
    add(
        "visualModel = await PenEngine.load(await PenEngine.unpack(args));",
        """const files = await PenEngine.unpack(args);
    visualModel = await PenEngine.load(files);
    LineReader.reset(files.atlas);""",
    )
    before = 'if (op === "prepare")'
    add(
        before,
        """if(op === "line-load") return send(await LineReader.load(args));
    if(op==="measure") return send(LineReader.scan(args));
    """
        + before,
    )
    add("if (worker) worker.terminate();", "if (worker) worker.terminate();\nlineWorker=lineJob=null;")
    add("const prepare = (...parts)", read("line_bridge.js") + "\nconst prepare = (...parts)")
    add("    cut,\n    clear,", "    cut,\n    scan,\n    clear,")
    add(
        "    label();\n    describe();\n    if (selection",
        "    scanPane.show();\n    label();\n    describe();\n    if (selection",
    )
    before = "    const k = ++snapshot;"
    add(before, before + "\n    scanPane.reset();")
    add(
        "  async function input() {",
        read("line_panel.js") + "\n  async function input() {\nconst scans=[];",
    )
    add(
        'q = (await pen.cut(img, $("whole").checked ? "mark" : "auto")).cells;',
        'q = $("whole").checked ? (await pen.cut(img, "mark")).cells : await scanPane.read(img,"q",scans);',
    )
    add(
        "if (file) source.push((await pen.cut(file)).cells);",
        'if (file) source.push(await scanPane.read(file,"s",scans));',
    )
    add("question: await pen.prepare(q),", "scans,question: await pen.prepare(q),")
    add(
        "drawInput(state.question, state.source);",
        "drawInput(state.question, state.source);\nscanPane.set(state.scans);",
    )
    add("drawInput(question, source);", "drawInput(question, source);\nscanPane.set(data.scans);")
    add('    "whole",\n  ]) {', '    "whole",\n    "scanMode",\n  ]) {')
    add(
        '$("whole").checked = false;\n    $("withSource").open = false;',
        '$("whole").checked = false;\n$("scanMode").value="lines";\n$("withSource").open=false;',
    )
    before = 'tr("Checkpoint SHA-256",'
    add(
        before,
        '(247220).toLocaleString("en") + " " + tr("line reader weights","个行识别参数"),\n' + before,
    )
    before = '<script type="text/plain" id="pen-worker">'
    add(
        before,
        '<script type="application/json" id="pen-sheets">'
        + _bundle(sheets).decode("utf8")
        + "</script>\n"
        + '<script type="application/json" id="pen-lines">'
        + _bundle(spec).decode("utf8")
        + "</script>\n"
        + before,
    )
    if body.count(marker) != 1:
        raise ValueError("Duplicated model")
    data = body.encode("utf8").replace(marker.encode(), chunk)
    i, j, _ = _span(data, b"data")
    if data[i:j] != chunk or _span(data, b"lines")[2] != spec:
        raise ValueError("Changed weights")
    return data


def build(original, original_sha256):
    """Add a line reader to a pinned writer, without a second copy of the press."""
    from equisymbol import revise

    template = Path(original)
    plain = template.read_bytes()
    if web.signature(plain) != original_sha256 or len(plain) > revise.LIMIT:
        raise ValueError("Expected the current compact writer")
    base = revise._span(plain, b"data")[2]
    card = revise._span(plain, b"card")[2]
    if web.html_bytes(base, card) != plain:
        raise ValueError("Expected the sealed, unmodified base scaffold")
    if card["eye"] != 908352 or card["writer"] != 4107678:
        raise ValueError("Unexpected architecture")
    protocol = web.ROOT / web.small_pen.model.PUBLIC / "student/browser/reader/protocol.md"
    if web.signature(protocol.read_bytes()) != PROTOCOL or PREDICT[1] != DETECTOR:
        raise ValueError("Unregistered reader")
    assets = web.pack_blobs(line_files())
    data = install(plain, assets)
    if len(data) > revise.LIMIT:
        raise ValueError("Oversized document")
    paths = [web.HOME / n for n in (*web.STATIC, *STATIC)] + [
        Path(__file__).resolve(),
        Path(web.__file__).resolve(),
        Path(revise.__file__).resolve(),
        protocol,
        PREDICT[0],
    ]
    return data, dict(
        original_sha256=original_sha256,
        original_bytes=len(plain),
        writer=card,
        packet_sha256=base["sha256"],
        line_parameters=247220,
        line_reader=DETECTOR,
        reader={k: v for k, v in assets.items() if k != "payload"},
        base64_bytes=len(assets["payload"]),
        wasm_line_memory=MEMORY,
        wasm_writer_memory=web.WASM_BYTES,
        compressed_bytes=len(base64.b64decode(assets["payload"])),
        html_bytes=len(data),
        html_sha256=web.signature(data),
        bindings={str(f.relative_to(web.ROOT)): web.signature(f.read_bytes()) for f in paths},
    )


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("writer", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    data, card = build(args.writer, args.sha256)
    dest = args.directory
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "writer-lines.html").write_bytes(data)
    report = dest / "lines.json"
    report.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(web.signature(report.read_bytes()))
