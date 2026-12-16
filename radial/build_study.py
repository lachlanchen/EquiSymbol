"""Generate one browser entry point from two verified, stand-alone releases.

The small web client uses only JSON data elements from the same origin. The
offline document embeds those elements verbatim. No fetched program runs.
"""

from __future__ import annotations

from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

from . import build_chronicle, build_line_pen, build_web_pen
from .stream_edition import CAPTIONS

HOME = Path(__file__).resolve().parent / "offline"
ROOT = HOME.parent.parent
ATLAS_SHA = "cdf871d2012fce349801baa7f14425f08e38c70da01c0ccb8566f30a585da8ed"
TABLES = {
    "initial": "fbc86035e27a19ee6f8d3a18faf0428b872bf00ba2dc8864f94498869faf8c89",
    "complete": "b7badd66c581042153e5115a1d355da504874c0f7d26467029311c87390ad605",
}
PEN = ("pen-card", "pen-data", "pen-lines", "pen-sheets")
STUDY = ("study.html", "study.css", "study_boot.js", "study_engine.js", "study_ui.js")
CONVERTERS = ("atlas_index.js", "atlas_bridge.js")
ALGORITHM = "equisymbol-study/1"


def digest(data):
    return sha256(data).hexdigest()


def replace(s, key, value):
    if s.count(key) != 1:
        raise ValueError("Incompatible reader source", key[:36])
    return s.replace(key, value)


def read(name):
    return (HOME / name).read_text(encoding="utf8")


def extract(raw, opening):
    if raw.count(opening) != 1:
        raise ValueError("Expected one element", opening)
    pos = raw.index(opening) + len(opening)
    return raw[pos : raw.index("</script>", pos)]


def load_json(raw, key):
    value = extract(raw, f'<script type="application/json" id="{key}">')
    if "<" in value or not isinstance(json.loads(value), dict):
        raise ValueError("Invalid JSON element", key)
    return value


def programs():
    # Rebuild executable code from local, fixed sources, never from a downloaded app.
    blank = build_line_pen.install(build_web_pen.html_bytes({}, {}), {}).decode()
    worker = extract(blank, '<script type="text/plain" id="pen-worker">')
    match = re.findall(r"<script>(.*?)</script>", blank, re.S)
    if len(match) != 3:
        raise ValueError("Writer script layout changed")
    frame, bridge, _ = match
    # Expose the same press used by the running model, without copying the
    # underlying all-weights ArrayBuffer across the worker boundary.
    worker = replace(
        worker,
        "      clear: shelf.empty,",
        """      inventory(names) {
        const alphabet=new TextDecoder("utf-8",{fatal:true,ignoreBOM:true}).decode(files.alphabet);
        const idx=new Set(alphabet);
        const fallback=Array.from(names).filter(c=>!idx.has(c)).map(c=>[c,press.mark(c)]);
        return {alphabet, packed:files.atlas.slice(), fallback};
      },
      clear: shelf.empty,""",
    )
    ok = 'if (op === "prepare")'
    worker = replace(
        worker, ok, 'if(op==="inventory") return send(visualModel.inventory(args));\n    ' + ok
    )
    bridge = replace(
        bridge,
        "    card,\n    restore,",
        '    inventory: names=>call("inventory",names),\n    card,\n    restore,',
    )
    core = build_chronicle.script()
    needle = read("relay.js")
    if core.count(needle) != 1:
        raise ValueError("Atlas boundary changed")
    core = core[: core.index(needle)]
    # Share the decompressed print inventory with the index at startup.
    core = replace(
        core,
        "const text = printable(data.font.chars, await unpack(data.font.tiles));",
        "const stock = await unpack(data.font.tiles);\n    const text = printable(data.font.chars,stock);",
    )
    core = replace(
        core,
        "      printable: text.dictionary.size,",
        "      stock,\n      printable: text.dictionary.size,",
    )
    atlas = "const StudyAtlas=(()=>{\n" + core + "\nreturn ChronicleReader;\n})();"
    pack = [frame, bridge, atlas, *map(read, CONVERTERS), read("study_engine.js")]
    return worker, "\n".join(pack)


def specs(template: Path, pin: str, *, fixture=False):
    if template.stat().st_size > 64 << 20:
        raise ValueError("Unexpected writer size")
    data = template.read_bytes()
    if digest(data) != pin:
        raise ValueError("Writer signature differs")
    atlas = (ROOT / "docs/forms.html").read_bytes()
    if digest(atlas) != ATLAS_SHA:
        raise ValueError("Atlas signature differs")
    strings = data.decode("utf8")
    source = {k: load_json(strings, k) for k in PEN}
    source["pack"] = load_json(atlas.decode("utf8"), "pack")
    card = json.loads(source["pen-card"])
    if card["writer"] != 4107678 or card["eye"] != 908352:
        raise ValueError("Expected the compact model")
    if fixture:
        if card["sha256"] != "test":
            raise ValueError("Use only the development fixture")
    elif card["display"] != "EquiSymbol · Guided" or any(
        not re.fullmatch(r"[a-f0-9]{64}", card[key]) for key in ("sha256", "fit")
    ):
        raise ValueError("Expected a verified Guided model")
    meta = dict(
        format=ALGORITHM,
        fixture=fixture,
        pen=dict(file="writer-lines.html", bytes=len(data), sha=pin, keys=list(PEN)),
        atlas=dict(file="forms.html", bytes=len(atlas), sha=ATLAS_SHA, keys=["pack"]),
        fields={k: digest(v.encode()) for k, v in source.items()},
        tables=TABLES,
        captions=[list(pair) for pair in CAPTIONS.values()],
        stages=list(CAPTIONS),
        checkpoint=card["sha256"],
    )
    return meta, source


def compile_pair(meta, source):
    """Return a network client and a local edition sharing all executable bytes."""
    worker, models = programs()
    css, boot, app = map(read, ("study.css", "study_boot.js", "study_ui.js"))
    for script in (boot, worker, models, app):
        if re.search("</script", script, re.I):
            raise ValueError("Script terminator")
    if "</style" in css.lower():
        raise ValueError("Style terminator")
    public = read("study.html")
    for k, v in dict(
        CSS=css,
        WORKER=worker,
        MODELS=models,
        BOOT=boot,
        APP=app,
        NOTICES=escape(build_web_pen.credits()),
    ).items():
        public = replace(public, "/*STUDY_" + k + "*/", v)

    def render(online):
        spec = json.dumps(dict(meta, online=online), ensure_ascii=True, separators=(",", ":"))
        body = replace(public, "/*STUDY_META*/", spec)
        body = replace(body, "/*STUDY_NETWORK*/", "'self'" if online else "'none'")
        data = (
            ""
            if online
            else "\n".join(
                f'<script type="application/json" id="{key}">{val}</script>'
                for key, val in source.items()
            )
        )
        return replace(body, "<!--STUDY_ASSETS-->", data).encode()

    return render(True), render(False)


def build(template, pin, *, fixture=False):
    meta, source = specs(template, pin, fixture=fixture)
    web, standalone = compile_pair(meta, source)
    return (
        web,
        standalone,
        dict(
            provenance=meta,
            web=dict(sha=digest(web), bytes=len(web)),
            standalone=dict(sha=digest(standalone), bytes=len(standalone)),
            code={
                str(p.relative_to(ROOT)): digest(p.read_bytes())
                for p in [
                    Path(__file__).resolve(),
                    Path(build_chronicle.__file__),
                    Path(build_web_pen.__file__),
                    Path(build_line_pen.__file__),
                    HOME.parent / "stream_edition.py",
                    *(HOME / f for f in (*STUDY, *CONVERTERS)),
                ]
            },
            programs=[digest(q.encode()) for q in programs()],
        ),
    )
