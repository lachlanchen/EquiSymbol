"""Assemble a local launcher next to the linked read-only edition."""

from hashlib import sha256
import json
from pathlib import Path
import os
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / ".local/stream-v1"
KIT = LOCAL / "illustrated-port/edition"
SHELL = KIT / "tools/ilm-glyph-studio"
HOME = LOCAL / "ready-studio"
RUN = "ilm-glyph-studio"
SOURCES = ("runtime.py", "studio.py", "choice.js", "choice.css", "page.py")
CHECK = "bf1370f597985cd353501bfa7e2be2d39108c88df593c050f6c2c740991e14e5"
PRIOR = "918d0894722129d36da36b61edc99a87d01098edea9e87c9d09c33eec9294528"


def digest(data):
    return sha256(data).hexdigest()


def launcher(raw):
    if digest(raw) != PRIOR:
        raise ValueError("Expected the original isolated launcher")
    script = raw.decode()
    # Hand every non-browser request to the unmodified CLI and its preflight.
    intro = """app="$(dirname "$(readlink -f "$0")")"
root="$(readlink -e "$app/../../illustrated-port/edition")"
for arg in "$@"; do
    case "$arg" in
        --no-open|--port|--port=[0-9]*|[0-9]*) ;;
        *) exec "$root/tools/ilm-glyph-studio" "$@" ;;
    esac
done
cd "$root"
"""
    script = (
        script[: script.index("root=")]
        + intro
        + script[script.index("export ILM_CALLER_DIRECTORY=") :]
    )
    return (
        script[: script.index("from equisymbol.glyph_studio.__main__")]
        + """import runpy
app=sys.argv.pop(1)
sys.path.insert(1,app)
runpy.run_path(app+"/studio.py",run_name="__main__")' "$root" "$app" "$@"
"""
    ).encode()


def assemble():
    plan = (ROOT / "evidence/stream-v1/illustrated-port/check.json").read_bytes()
    if digest(plan) != CHECK or not json.loads(plan)["verified"]:
        raise ValueError("Expected the verified Glyph Studio installation")
    files = {key: (HERE / key).read_bytes() for key in SOURCES}
    files[RUN] = launcher(SHELL.read_bytes())
    pins = {k: digest(v) for k, v in files.items()}
    code = digest(json.dumps(pins, sort_keys=True).encode())
    out = HOME / code[:16]
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=HOME) as tmp:
            layer = Path(tmp) / "entry"
            layer.mkdir(mode=0o700)
            for key, raw in files.items():
                (layer / key).write_bytes(raw)
            (layer / RUN).chmod(0o700)
            layer.rename(out)
    if any(
        digest((out / key).read_bytes()) != v for key, v in pins.items()
    ) or not os.access(out / RUN, os.X_OK):
        raise ValueError("The overlay differs from its sources")
    return out / RUN, dict(files=pins, base=CHECK, original=PRIOR, layer=code)


if __name__ == "__main__":
    os.umask(0o077)
    print(assemble()[0])
