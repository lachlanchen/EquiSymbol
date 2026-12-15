"""Build and audit the local three-reader edition. All inference is on pixels."""

import argparse
import base64
import json
from pathlib import Path

from safetensors.numpy import load_file

from . import build_pocket as pocket
from .build_pocket import HOME, ROOT, digest, require, replace1

FOLDER = ROOT / "evidence/stream-v1/page-encoder/glance/parallel/"
PINS = {
    "original": pocket.FIT,
    "more": "6cfc961e9cd93fd9572f39b190b27cb3f771d8472d335a861e5cf7a0aeb89591",
    "together": "10b9b512971b0b6b00a4e28d2ee05d2223d2d45d3bee83815eaf07c2225e5cb2",
}
SCOPE = "3768c641f36925c6ecf07a99d8da65e446dd317ef3ff18b17412e8fe1fe3ab59"
FILES = ("bilingual.js", "bilingual_ui.js", "bilingual.html", "bilingual.css")
DEMO = {
    "traditional": [
        "誰把第一張照片放進了相冊？",
        "林老師在湖邊拍了三張照片。回到學校以後，小周把第一張照片放進了相冊，小李把另外兩張貼在牆上。",
    ],
    "river": [
        "河岸邊的舊圖書館建於哪一年？",
        "河岸邊的舊圖書館建於一九二三年。它在一九八六年遷往市中心，新館旁有一座小公園。",
    ],
    "ferry": [
        "Which boat carried the mail?",
        "The Violet brought fruit to the island. The Willow carried the mail. The Wave carried passengers back to town.",
    ],
}


def stored(name):
    if name == "original":
        return pocket.state()
    card = json.loads(require(FOLDER / (name + ".json"), PINS[name]))
    path = (ROOT / card["file"]).resolve()
    if not (
        name == card["arm"]
        and path.is_relative_to(ROOT)
        and card["ancestor"] == pocket.FIT
        and card["steps"] == card["total"] == 14830
        and card["parameters"] == 381666
    ):
        raise ValueError(name)
    require(path, card["weights"])
    return load_file(str(path))


def script():
    ui = (HOME / "bilingual_ui.js").read_text()
    code = (HOME / "reader.js").read_text()
    changes = [
        (
            'const demos = ["story", "chinese", "orbit"];',
            "Object.assign(sample, "
            + json.dumps(DEMO, ensure_ascii=False)
            + ");\n  const demos=Object.keys(sample);",
        ),
        ("function localize() {", ui + "\n  function localize() {"),
        (
            't("EquiSymbol · 视觉阅读器", "EquiSymbol · Visual reader")',
            't("EquiSymbol · 双语对读","EquiSymbol · Parallel readings")',
        ),
        ('if (ready) {\n      el("hash")', 'if (ready) {\n      explain();\n      el("hash")'),
        ("function empty() {", "function empty() {\n    clearComparison();"),
        (
            "const observation = engine.observe(q, p);",
            'const input=engine.observe(q,p);\n      const observation=el("hideQ").checked ? PocketPanel.hide(input) : input;',
        ),
        (
            "result = { observation, win, ink, projection, latency };",
            "result = { observation, win, ink, projection, latency, others:compareAnswers(observation,win) };",
        ),
        ("document.body.dataset.complete =", "moreAnswers();\n    document.body.dataset.complete ="),
        ('endsWith("/reader.html")', 'endsWith("/bilingual.html")'),
        (
            "engine = await PocketEngine.restore(data);\n    Object.assign(info, { data_sha256: data.data_sha256, format: data.format, weights: data.weights });",
            "panel=await PocketPanel.load(data);\n    setChoices();",
        ),
        ('en ? "story" : "chinese"', 'en ? "story" : "traditional"'),
    ]
    for old, new in changes:
        code = replace1(code, old, new)
    return code


def page(data):
    raw = pocket.page(data).decode()
    program = (HOME / "bilingual.js").read_text() + "\n" + script()
    if "</script" in program.lower():
        raise ValueError("Unsafe script delimiter")
    extras = "".join(
        f'<button id="{key}" data-zh="{z}" data-en="{e}"></button>'
        for key, z, e in (
            ("traditional", "繁體相冊", "繁體"),
            ("river", "圖書館", "Library"),
            ("ferry", "渡船", "Ferry"),
        )
    )
    changes = [
        ("<title>EquiSymbol · Visual reader", "<title>EquiSymbol · Parallel readings"),
        (
            "A 381,666-parameter reader for private, on-device passage questions.",
            "Compare three 381,666-parameter visual readers on a passage, locally.",
        ),
        (
            'data-zh="视觉阅读器" data-en="Visual reader"',
            'data-zh="双语对读" data-en="Parallel readings"',
        ),
        ('data-zh="中文相册" data-en="中文"', 'data-zh="简体相册" data-en="简体"'),
        (
            'data-zh="从原文中找答案" data-en="Find an answer on the page"',
            'data-zh="同一页，三种读法" data-en="One page, three readings"',
        ),
        ('<button id="orbit"', extras + '<button id="orbit"'),
        (
            '<section class="columns">',
            (HOME / "bilingual.html").read_text() + '<section class="columns">',
        ),
        (
            '<div id="warning"',
            '<section id="readings" hidden></section><p id="compareNote" aria-live="polite" hidden></p>\n <div id="warning"',
        ),
        ("</style>", (HOME / "bilingual.css").read_text() + "</style>"),
        (
            'download="EquiSymbol-Reader.html" href="./reader.html"',
            'download="EquiSymbol-Bilingual.html" href="./bilingual.html"',
        ),
        ("381,666</span><a hidden", "3 × 381,666</span><a hidden"),
        ((HOME / "reader.js").read_text(), program),
    ]
    for old, new in changes:
        raw = replace1(raw, old, new)
    return raw.encode()


def build():
    scope = require(FOLDER / "reader/scope.md", SCOPE).decode()
    if any(txt not in scope for ex in DEMO.values() for txt in ex):
        raise ValueError("Changed demonstrations")
    engine = pocket.compile_engine()
    raw = {}
    for key, pin in PINS.items():
        data = pocket.assets(engine, stored(key), "f32")
        del data["kernel"], data["kernel_sha256"]
        raw[key] = {**data, "fit": pin}
    data = dict(kernel=base64.b64encode(engine).decode(), kernel_sha256=digest(engine), arms=raw)
    html = page(data)
    sources = [HOME.parent / s for s in pocket.PINS] + [HOME / s for s in (*pocket.FILES, *FILES)]
    sources.extend((pocket.VOCAB, Path(__file__), Path(pocket.__file__)))
    info = dict(
        scope=SCOPE,
        arms={k: {f: v for f, v in obj.items() if f != "data"} for k, obj in raw.items()},
        kernel_sha256=digest(engine),
        page_sha256=digest(html),
        bytes=len(html),
        vocab_bytes=len(pocket.vocabulary()),
        bindings={str(f.resolve().relative_to(ROOT)): digest(f.read_bytes()) for f in sources},
    )
    return html, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("receipt", type=Path)
    opt = p.parse_args()
    html, info = build()
    with opt.output.open("xb") as f:
        f.write(html)
    with opt.receipt.open("x") as f:
        print(json.dumps(info, indent=2), file=f)
    print(info["page_sha256"], info["bytes"])


if __name__ == "__main__":
    main()
