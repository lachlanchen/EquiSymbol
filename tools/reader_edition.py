"""Separate the camera and the chosen translation rule from their test reports.

Run in the verified checkout. The new directory has its own file inventory
and can in turn be checked or linked using tools/illustrated_port.py.
"""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__:
    from . import illustrated_port as app
else:
    import illustrated_port as app

BASE = app.base
STORE = "models/glyph-stream/optics"
STUDY = "evidence/stream-v1"
CORE = "62f2b06d72db87e4ccba6ccfbec1d0752deeab48df549f99a04befe4cd42a6e8"
SUPPLIED = "7d62f66513f84d224ddbc2e6604451640d81b2df7fd40bc9d4740275fcdeff46"
DROPS = {
    f"{STUDY}/open-reading/site.json",
    f"{STUDY}/pictured-reading/examples/columns.png",
    f"{STUDY}/phrase-ink/choice.json",
    f"{STUDY}/coherent-reading/export.json",
    f"{STUDY}/coherent-reading/site.json",
    f"{STUDY}/coherent-reading/browser.json",
    "docs/read-page.html",
}


def encode(x):
    return (json.dumps(x, sort_keys=True, indent=2) + "\n").encode()


def only(x, *fields):
    return {k: x[k] for k in fields}


def metadata(root):
    def report(name):
        return json.loads((root / STUDY / (name + ".json")).read_bytes())

    a = report("open-reading/site")["spec"]
    b = report("coherent-reading/browser")
    s = report("coherent-reading/site")
    e = report("coherent-reading/export")
    rule = report("phrase-ink/choice")
    if not (
        b["verified_ui"]
        and b["passes"]
        and s["eligible"]
        and all(x["verified"] for x in (b, s, e, rule))
        and b["engine"] == s["engine"] == e["engine"]
        and e["model"]["base"] == a["sha"]
        and (e["cut"] if s["support"] else None) == s["spec"]["cut"]
    ):
        raise ValueError("Incomplete camera release")
    raw = (root / "docs/read-page.html").read_bytes()
    tag = b"function loadUpdate(){return "
    if raw.count(tag) != 1 or sha256(raw).hexdigest() != s["files"]["read-page.html"]:
        raise ValueError("Expected one published camera")
    record = json.loads(raw.split(tag)[1].split(b"\n", 1)[0][:-1])
    delta = b64decode(record.pop("bytes"), validate=True)
    if (
        record != e["model"]
        or sha256(delta).hexdigest() != record["sha"]
        or len(delta) != record["size"]
    ):
        raise ValueError("Invalid camera")
    return {
        "reader.json": encode(dict(spec=only(a, "sha", "file", "raw", "size"))),
        "adapter.eqm": delta,
        "camera.json": encode(
            dict(**only(e, "model", "tilt", "engine"), cut=s["spec"]["cut"])
        ),
        "rule.json": encode(only(rule, "method", "updated", "chosen")),
    }


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected serving code")
    return source.replace(old, new)


def without(source, start, end):
    if (
        source.count(start) != 1
        or source.count(end) != 1
        or source.index(start) >= source.index(end)
    ):
        raise ValueError("Unexpected UI markers")
    return source[: source.index(start)] + source[source.index(end) :]


def projection(root):
    """Change packaging and remove the bundled tour. Preserve all model computations."""
    parts = metadata(root)
    files = {f"{STORE}/{k}": v for k, v in parts.items()}

    def edit(path, fn):
        files[path] = fn((root / path).read_text()).encode()

    def pin(name):
        return sha256(parts[name]).hexdigest()

    a = "equisymbol/coherent_reading/installation.py"
    check = (
        (root / a).read_text().split("def checked(", 1)[1].split("def record(", 1)[0]
    )
    files[a] = (
        f'''"""Load the exported camera outside the browser."""
from hashlib import sha256
import json
from pathlib import Path
from .restore import ordered

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "{STORE}"
CAMERA = "{pin('camera.json')}"


def checked({check}def installed():
    spec = json.loads(checked(RELEASE / "camera.json", CAMERA))
    meta = spec["model"]
    raw = checked(RELEASE / "adapter.eqm", meta["sha"])
    if len(raw) != meta["size"]:
        raise ValueError("Incomplete camera")
    return ordered((raw, meta, spec["tilt"], spec["engine"], spec["cut"]))
'''
    ).encode()
    edit(
        "tools/read_glyphs.py",
        lambda s: replace(
            s,
            '"evidence" / "stream-v1" / "open-reading" / "site.json"',
            f'"{STORE}/reader.json"',
        ),
    )
    edit(
        "equisymbol/full_script/alphabet.py",
        lambda s: replace(s, f"{STUDY}/open-reading/site.json", f"{STORE}/reader.json"),
    )
    edit(
        "equisymbol/phrase_ink/runtime.py",
        lambda s: replace(
            replace(s, f"{STUDY}/phrase-ink/choice.json", f"{STORE}/rule.json"),
            "83daf2037e671d9f0576c9dcdea759547365e54bf3b80bf4ad24a90593d7db03",
            pin("rule.json"),
        ),
    )
    edit(
        "equisymbol/studio_ink/server.py",
        lambda s: replace(
            without(s, "EXAMPLE = (", "def boxes("),
            '        elif self.path == "/tour.png":\n            self.send("image/png", EXAMPLE.read_bytes())\n',
            "",
        ),
    )
    edit(
        "equisymbol/studio_ink/ui/studio.js",
        lambda s: without(
            s, '$("sample").onclick = async () => {', "async function post(payload)"
        ),
    )
    edit(
        "equisymbol/studio_ink/ui/index.html",
        lambda s: replace(
            s,
            '        <button id="sample" class="plain" data-t="sample"></button>\n',
            "",
        ),
    )
    return files


def plan(root):
    app.verify(root, expected=SUPPLIED, external=False)
    old, old_pin = BASE.manifest(root)
    ext, _ = app.inventory(root)
    if old_pin != CORE or not DROPS <= old["files"].keys():
        raise ValueError("Unexpected base data")
    files = projection(root)
    active = set(old["files"]) - DROPS
    if {x for x in files if not x.startswith(STORE + "/")} - active:
        raise ValueError("Unknown projected module")

    def describe(raw):
        return [len(raw), sha256(raw).hexdigest()]

    table = {k: v for k, v in old["files"].items() if k in active}
    table.update({f: describe(raw) for f, raw in files.items()})
    core = encode(dict(old, files=table))
    patch = encode(dict(ext, previous=sha256(core).hexdigest()))
    files[str(BASE.MANIFEST)] = core
    files[str(app.MANIFEST)] = patch
    keep = (active | set(ext["files"])) - files.keys()
    if any(f.startswith(("data/", "tests/", "evidence/")) for f in (*keep, *files)):
        raise ValueError("Unexpected research material")
    return keep, files, sha256(patch).hexdigest()


def create(destination, root=BASE.ROOT):
    links, parts, key = plan(root)
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".reader-") as d:
        tree = Path(d) / "files"
        for name in sorted(links | parts.keys()):
            out = tree / name
            out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if name in parts:
                with out.open("xb") as f:
                    f.write(parts[name])
            else:
                os.link(BASE.item(root, name), out, follow_symlinks=False)
        receipt = app.verify(tree, external=False, expected=key)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        tree.rename(dest)
    return receipt


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) != 2:
        sys.exit("python tools/reader_edition.py NEW_DIRECTORY")
    print(json.dumps(create(sys.argv[1])))
