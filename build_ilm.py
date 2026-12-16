"""Dependency-free PEP 517 wheel builder. Package an explicit, reproducible release.

Run python -m pip wheel --no-deps --no-build-isolation . -w build
The library is nested so another project named radial can coexist.
"""

import ast
from base64 import urlsafe_b64encode
from hashlib import sha256
import importlib.util
from pathlib import Path
import json
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

BASE = Path(__file__).resolve().parent
NAME = "equisymbol_ilm"
VERSION = "0.9.0"
RELEASE = f"{NAME}-{VERSION}"
INFO = RELEASE + ".dist-info/"
TAG = "py3-none-any"
FILENAME = RELEASE + "-" + TAG + ".whl"
PACKAGE = "equisymbol/"
EYE = Path("models/glyph-stream")
RECEIPTS = Path("evidence/stream-v1/page-encoder/writing/whole-ink")
ENTRY = (
    "__init__",
    "__main__",
    "train",
    "train_pairs",
    "read_pairs",
    "predict",
    "runtime",
    "exchange",
    "budget",
    "competition",
    "learning",
    "documents",
    "jepa",
    "alphabet",
    "impressions",
    "relations",
    "compact",
    "feedback",
    "choices",
    "library",
    "consult",
    "optics",
    "edition",
    "desk",
    "code",
    "registry",
    "lines",
    "vision",
    "scene",
    "pipeline",
    "stream",
    "continuation",
    "continue_ink",
    "horizon",
    "ink_view",
    "writer",
    "automatic",
    "decide",
    "draft",
    "drawing",
    "edges",
    "layout",
    "lessons",
    "model",
    "one",
    "one_law",
    "paths",
    "printable",
    "quotation",
    "rapid",
    "recover",
    "revise",
    "spell",
    "teach",
    "tilt",
    "tune",
)
ASSETS = (
    "access/subject.safetensors",
    "access/full.safetensors",
    "access/residual.safetensors",
    "lines/center-predict.safetensors",
    "tiles/fonts-hanazono.LICENSE.txt",
    "tiles/fonts-noto-cjk.LICENSE.txt",
    "tiles/manifest.json",
    "tiles/palette.bin",
    "bytes.json",
    "lines/ranker.json",
    "prediction/models.json",
    "prediction/effect.safetensors",
    "prediction/detached.safetensors",
    "pen/paint.u8",
    "pen/unambiguous.i32",
    "pen/writer.safetensors",
    "swaps/worst.safetensors",
    "landmarks/budget.safetensors",
    "impressions/604223-detached.safetensors",
    "impressions/relations/604223-native.safetensors",
    "reading/cuts/eye.safetensors",
    "lessons/aliases.json",
    "spell/readings.bin",
    "spell/compatible.u8",
)
KERNELS = (
    "stream_glance_cpu.cpp",
    "stream_thumbnail.cpp",
    "stream_budget_cpu.cpp",
    "stream_field_cpu.cpp",
    "offline/frame.js",
    "offline/camera.js",
    "offline/columns.js",
    "offline/spacing.js",
    "offline/texture.js",
)


def read(name):
    p = BASE / name
    if p.resolve() != p or not p.is_file():
        raise ValueError("Expected regular project file", name)
    data = p.read_bytes()
    if str(BASE).encode() in data and p.suffix in (".py", ".js", ".cpp", ".json"):
        raise ValueError("Absolute local path in release", name)
    return data


def modules():
    """Follow package imports starting from the public heads and commands."""
    queue = ["radial.ilm.pen"] + [f"equisymbol.{n}" for n in ENTRY]
    seen = set()
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        path = Path(*name.split(".")).with_suffix(".py")
        if not (BASE / path).is_file():
            continue  # a symbol in a from-import
        raw = read(path).decode("utf8")
        for node in ast.walk(ast.parse(raw)):
            if isinstance(node, ast.ImportFrom):
                ref = importlib.util.resolve_name(
                    "." * node.level + (node.module or ""), name.rsplit(".", 1)[0]
                )
                if ref.split(".")[0] == "research":
                    raise ValueError("Research dependence", name, ref)
                if ref.split(".")[0] == "radial":
                    queue.extend([ref] + [ref + "." + x.name for x in node.names])
            elif isinstance(node, ast.Import):
                if any(x.name.split(".")[0] in ("radial", "research") for x in node.names):
                    raise ValueError("Use explicit from-imports", name)
        raw = re.sub(r"(?m)^([ \t]*from )radial(?=\.| )", r"\1equisymbol.radial", raw)
        compile(raw, str(path), "exec")
        yield str(path) if name.startswith("equisymbol.") else PACKAGE + str(path), raw.encode("utf8")


def archive(name):
    """Retain only the original data elements. Exclude scripts, examples and score ledgers."""
    key = {"book": "parameters", "bilingual": "pack"}[name]
    start = f'<script type="application/json" id="{key}">'.encode()
    full = read("docs/" + name + ".html")
    if full.count(start) != 1:
        raise ValueError("Ambiguous embedded model")
    data = json.loads(full.split(start, 1)[1].split(b"</script>", 1)[0])
    if name == "bilingual":
        clean = dict(
            arms={
                group: {
                    k: data["arms"][group][k] for k in ("data", "parameters", "data_sha256", "format")
                }
                for group in ("original", "more", "together")
            }
        )
    else:
        clean = {k: data[k] for k in ("kernel", "state")}
    return start + encode(clean) + b"</script>"


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def collect():
    body = dict(modules())
    body[PACKAGE + "ink_view.html"] = read("equisymbol/ink_view.html")
    for p in ("radial/__init__.py", "radial/ilm/__init__.py"):
        body[PACKAGE + p] = read(p)
    for p in (
        [Path("radial") / k for k in KERNELS]
        + [EYE / k for k in ASSETS]
        + [RECEIPTS / (k + ".json") for k in ("fit", "schedule", "atlas")]
    ):
        body[PACKAGE + str(p)] = read(p)
    for name in ("bilingual", "book"):
        body[PACKAGE + "docs/" + name + ".html"] = archive(name)
    body[PACKAGE + "manifest.json"] = encode(
        {
            k.removeprefix(PACKAGE): dict(bytes=len(v), sha256=sha256(v).hexdigest())
            for k, v in body.items()
        }
    )
    return body


def metadata():
    extra = [
        x for x in read("requirements-ink.txt").decode().splitlines() if x and not x.startswith("#")
    ]
    fields = [
        "Metadata-Version: 2.3",
        "Name: equisymbol-ilm",
        f"Version: {VERSION}",
        "Summary: Visual language streams, non-destructive quotation, masked prediction and ink generation",
        "Project-URL: Source, https://github.com/lachlanchen/EquiSymbol",
        "Requires-Python: >=3.10",
        "Provides-Extra: learn",
        "Provides-Extra: regions",
        'Requires-Dist: scipy>=1.10,<2; extra == "regions"',
        "Provides-Extra: qwen",
        'Requires-Dist: tokenizers>=0.21,<1; extra == "qwen"',
        'Requires-Dist: torch>=2.6,<3; extra == "learn"',
    ]
    return ("\n".join(fields + ["Requires-Dist: " + x for x in extra]) + "\n\n").encode()


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    output = Path(wheel_directory)
    output.mkdir(parents=True, exist_ok=True)
    body = collect()
    body[INFO + "METADATA"] = metadata()
    body[INFO + "WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: equisymbol\nRoot-Is-Purelib: true\nTag: {TAG}\n".encode()
    )
    pairs = sorted(body.items(), key=lambda x: (x[0].startswith(INFO), x[0]))
    record = []

    def add(z, k, v):
        f = ZipInfo(k, (2026, 1, 1, 0, 0, 0))
        f.external_attr = 0o100644 << 16
        f.create_system = 3
        z.writestr(f, v, compress_type=ZIP_DEFLATED, compresslevel=6)

    with ZipFile(output / FILENAME, "w") as z:
        for k, v in pairs:
            add(z, k, v)
            code = urlsafe_b64encode(sha256(v).digest()).rstrip(b"=").decode()
            record.append(f"{k},sha256={code},{len(v)}\n")
        add(z, INFO + "RECORD", ("".join(record) + INFO + "RECORD,,\n").encode())
    return FILENAME
