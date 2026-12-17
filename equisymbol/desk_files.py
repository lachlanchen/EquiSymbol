"""Take a visual question directly to the installed Book desk and export its native ink.

The CLI uses the same workspace, operations and limits as the interactive desk.
Each answer, its evidence and its question get independent, reusable .eqg packets.
"""

from __future__ import annotations

from argparse import Action, ArgumentParser
from base64 import b64decode, b64encode
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from radial.stream_folio import Folio
from .visible_reply import Carrier
from .visual_workspace import MAX_INPUT

INPUTS = ("image", "packet", "text", "tokens", "walsh", "mark", "frames")


class Append(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if self.dest == "source" and namespace.source:
            parser.error("Open a single source, then ask any number of questions")
        option = option_string.removeprefix("--")
        kind = option.removeprefix("question-") if option != "question" else "text"
        setattr(namespace, self.dest, [*(getattr(namespace, self.dest) or ()), (kind, values)])


def parser(op):
    p = ArgumentParser(prog="python READER " + op, description=__doc__, allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    note = {
        "text": "literal text",
        "tokens": "JSON list of native token IDs",
        "packet": "path to .eqg file",
        "walsh": "path to a coded stream",
        "image": "path to an image for automatic reading",
        "frames": "JSON list of paths to framed PNGs",
        "mark": "path to one picture",
    }
    for kind in INPUTS:
        group.add_argument(
            "--" + kind, dest="source", action=Append, metavar=kind.upper(), help=note[kind]
        )
        flag = "--question" if kind == "text" else "--question-" + kind
        p.add_argument(
            flag,
            dest="questions",
            action=Append,
            metavar=kind.upper(),
            help=note[kind] + " (repeatable)",
        )
    group.add_argument(
        "--lookup", action="store_true", help="Open the record selected by the first question"
    )
    p.add_argument(
        "--replace",
        action="append",
        default=[],
        metavar="I=MARK",
        help="Replace a zero-based working position by a mark or @image path",
    )
    p.add_argument("--output", type=Path, required=True, help="New folder for visual results")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    return p


def material(where, item):
    key, value = item
    if key == "text":
        return {key: value}
    if key == "tokens":
        return {key: json.loads(value)}

    def payload(name):
        if not isinstance(name, str):
            raise ValueError("Expected a file path")
        f = where / name
        if not f.is_file() or not 0 < f.stat().st_size <= MAX_INPUT:
            raise ValueError("Supply a nonempty regular file up to 24 MiB")
        return b64encode(f.read_bytes()).decode("ascii")

    if key == "frames":
        names = json.loads(value)
        if (
            not isinstance(names, list)
            or not 0 < len(names) <= 64
            or not all(isinstance(n, str) for n in names)
        ):
            raise ValueError("Supply a list of one to 64 frame files")
        if sum((where / p).stat().st_size for p in names) > MAX_INPUT:
            raise ValueError("Use at most 24 MiB of input frames")
        return {key: [payload(p) for p in names]}
    if key not in INPUTS:
        raise ValueError("Unknown ink source")
    return {key: payload(value)}


def replacement(where, expr):
    index, sep, data = expr.partition("=")
    if not sep or not data or not index.isdecimal():
        raise ValueError("Use --replace 2=x or --replace 2=@drawing.png")
    return int(index), material(
        where, ("mark", data[1:]) if data.startswith("@") and len(data) > 1 else ("text", data)
    )


def save_stream(joint, stream, where, stem):
    """Check both the code stream and the exact RGBA of the exported frames."""
    raw = b64decode(stream["packet"], validate=True)
    back = Carrier.receive(joint, raw)
    foil = back.ink
    if (
        sha256(raw).hexdigest() != stream["sha256"]
        or foil.fingerprint != stream["fingerprint"]
        or [c.digest for c in foil.cells] != stream["order"]
        or back.corrections != stream["corrected"]
    ):
        raise ValueError("A stream changed between selection and export")
    packet = stem + ".eqg"
    (where / packet).write_bytes(raw)
    frames = []
    offset = 0
    for i, body in enumerate(foil.pages(columns=32)):
        copy = Folio.read(body).strip_labels()
        if foil.cells[offset : offset + len(copy)] != copy.cells:
            raise ValueError("Framing changed a returned mark")
        offset += len(copy)
        name = stem + (f"-{i+1}" if i else "") + ".png"
        (where / name).write_bytes(body)
        frames.append({"name": name, "sha256": sha256(body).hexdigest()})
    if offset != len(foil) or offset != stream["count"]:
        raise ValueError("Missing framed marks")
    return {k: v for k, v in stream.items() if k != "packet"} | {"packet": packet, "frames": frames}


def record(app, directory, label, response):
    data = {k: v for k, v in response.items() if k not in ("revision", "shapes", "streams")}
    data["streams"] = {
        key: save_stream(app.joint, r, directory, label + "-" + key)
        for key, r in response.get("streams", {}).items()
    }
    return data


def run(app, op, a, where, root, digest):
    """Leave the observed and revised sources accessible even if the spelling fails."""
    if op not in ("find", "generate", "compose"):
        raise ValueError("Unknown operation")
    if not a.questions:
        raise ValueError("Give at least one --question, --question-image or equivalent")
    output = where / a.output
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new output folder")
    if output.resolve().is_relative_to(root):
        raise ValueError("Keep results outside the installation")
    output.parent.mkdir(parents=True, exist_ok=True)
    if a.lookup:
        page = app.submit(dict(op="lookup", question=material(where, a.questions[0])))
    else:
        page = app.submit(dict(op="load", source=material(where, a.source[0])))
    result = {"release": digest, "model": app.info, "op": op, "answers": []}
    with TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        folder = tmp / "report"
        folder.mkdir(mode=0o700)
        if page["status"] == "ok" and a.replace:
            result["initial"] = record(app, folder, "initial", page)
            for expr in a.replace:
                address, ink = replacement(where, expr)
                page = app.submit(dict(op="revise", revision=page["revision"], at=address, put=ink))
        result["source"] = record(app, folder, "source", page)
        if page["status"] == "ok":
            for i, item in enumerate(a.questions, 1):
                reply = app.submit(
                    dict(op=op, revision=page["revision"], question=material(where, item))
                )
                result["answers"].append(record(app, folder, f"q{i}", reply))
        (folder / "result.json").write_text(
            json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
        )
        folder.rename(output)
    return dict(
        result=str(output / "result.json"),
        status=page["status"],
        answers=[
            dict(
                status=r["status"],
                stop=r.get("stop"),
                text=r["streams"].get("answer", {}).get("text"),
                packet=r["streams"].get("answer", {}).get("packet"),
                selection=[r["start"], r["end"]] if "start" in r else None,
            )
            for r in result["answers"]
        ],
    )
