"""Read book illustrations in order and send the resulting glyphs back as a page."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import reading
from .visual_dialogue import form_answer

BROWSER = "4ddd2853397cf75f616c4ec04e4957120157d33a117390afb01888eae97a02e3"


def release():
    """Resolve the tested operation and writer without loading any backbone."""
    load = form_answer.document
    record = load("browser", BROWSER)
    name = record["chosen"]
    if name != "explicit" or not record["approved"]:
        raise ValueError("The release requires an explicit request for illustrations")
    check = record["operations"][name]
    if not (
        check["passed"]
        and check["first_pair"]
        and check["pairs"] >= 10
        and all(check["flags"][k] for k in ("request", "return", "ordinary"))
    ):
        raise ValueError("Missing interactive checks")
    result = load("result", record["result"])
    if form_answer.selected(result, name) != check["arm"]:
        raise ValueError("The browser and family results identify different models")
    frozen = load("freeze", result["freeze"])
    routes = load("routing", frozen["routing"])
    fit = load("fit", routes["fit"])
    path = form_answer.POLICIES / (check["arm"] + ".safetensors")
    if not path.is_file():
        raise FileNotFoundError(
            "Character history needs the local book collection and fitted reader. "
            "For the downloadable reader run python -m equisymbol.reading."
        )
    form_answer.order.checked(path, fit["models"][check["arm"]]["weights"])
    return routes["writer"]["writer"]["adapter"], record["result"]


@contextmanager
def open_history(device="0"):
    """Share one visual reader. Call interpret(question) to request original forms."""
    adapter, result = release()
    with reading.open_reader(
        model="predict",
        books="expanded",
        device=device,
        expected=adapter,
        replay=device != "cpu",
    ) as reader:
        yield form_answer.Forms.evaluate(reader, result, "explicit")


def save(drawing, out):
    """Keep the actual glyph stream separate from the captioned source trail."""
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new directory for this answer")
    record, assets = drawing.export()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        folder = Path(work) / "answer"
        folder.mkdir()
        for key, data in assets.items():
            target = (folder / key).resolve()
            if not target.is_relative_to(folder.resolve()):
                raise ValueError("Invalid drawing asset")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (folder / "record.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        if out.exists():
            raise FileExistsError("Output folder was created during this turn")
        folder.rename(out)
    return record


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="0", help="CUDA ordinal or cpu")
    cli.add_argument("--port", type=int, default=8193)
    cli.add_argument("--out", type=Path, help="New directory for one drawing request")
    src = cli.add_mutually_exclusive_group()
    for kind in ("text", "image", "glyphs", "tokens"):
        src.add_argument("--" + kind)
    a = cli.parse_args(argv)
    source = next(
        (
            (k, getattr(a, k))
            for k in ("text", "image", "glyphs", "tokens")
            if getattr(a, k) is not None
        ),
        None,
    )
    if bool(a.out) != (source is not None):
        cli.error("Supply one input and --out together, or neither for the browser")
    if a.out and a.out.exists():
        cli.error("Choose a new output folder")
    question = reading.file_input("--" + source[0], source[1]) if source else None
    with open_history(a.device) as forms:
        if source:
            data = save(forms.interpret(question), a.out)
            print(
                json.dumps(
                    dict(
                        title=data.get("title"),
                        status=data["status"],
                        stop=data["stop"],
                        drawings=len(data["rows"]),
                        record=str(a.out / "record.json"),
                    ),
                    ensure_ascii=False,
                )
            )
            return
        from .form_room import Room

        with Room(a.port, forms) as server:
            print(f"EquiSymbol · http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
