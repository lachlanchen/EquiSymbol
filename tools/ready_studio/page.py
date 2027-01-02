"""A small extension of the tested local edition's browser code."""

from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = "c2fe36e3aab125273126d50efdaf19e610b5afe4b544a8926aabcb376b7ca4d8"


def script(base):
    if sha256(base).hexdigest() != ORIGINAL:
        raise ValueError("Expected the standalone Glyph Studio client")
    # Register the extra action on the existing form. Preserve the same
    # file encoder, request checks, response decoder, downloads and reuse.
    source = base.decode("utf-8")
    for before, after in (
        (
            '$("run").onclick = async () => {',
            '$("run").onclick = async (source) => {\n  const quick = source === true;',
        ),
        (
            'args.temporary = $("temporary").checked;',
            'args.temporary = $("temporary").checked;\n      if (quick) args.layout = "quick-" + args.layout;',
        ),
        (
            'status("run", t(lock ? "busy" : "run_" + task));',
            'status("run", t(lock ? "busy" : "run_" + task));\n  if ($("quick")) updateChoice();',
        ),
        (
            'status("result", t("busy"));',
            'status("result", t(!quick && task !== "read" && !residentWriter ? "openWriter" : "busy"));',
        ),
        (
            "const obj = await post(args);",
            "const obj = await post(args);\n    residentWriter = obj.trace.writer_loaded;",
        ),
        (
            'if (doc) {\n    const txt = tag("p", spelling(doc), "draft");',
            'markChoice(d, o);\n  if (doc) {\n    const txt = tag("p", spelling(doc), "draft");',
        ),
    ):
        if source.count(before) != 1:
            raise ValueError("Installed client has changed")
        source = source.replace(before, after)
    return (
        b"let residentWriter=false;\n"
        + source.encode()
        + b"\n;\n"
        + (HERE / "choice.js").read_bytes()
        + b"\n"
    )


def augment(typ, raw):
    if typ.startswith("text/javascript"):
        return script(raw)
    if typ.startswith("text/css"):
        return raw + b"\n" + (HERE / "choice.css").read_bytes() + b"\n"
    return raw
