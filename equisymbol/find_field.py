"""Find a named field in a page image and return its value as original ink."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

from radial.stream_folio import Folio, png
from .form_reader import Reader


def load_image(path, as_folio):
    content = Path(path).read_bytes()
    return Folio.read(content) if as_folio else content


def export(reply, folder):
    result = reply.as_dict()
    result.update(status="returned" if reply.position is not None else "no_region", files={})
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True, mode=0o700)
    if reply.position is not None:
        (cell,) = reply.original.cells
        for name, body in (("value.png", png(cell.original())), ("stream.png", reply.original.framed())):
            if name == "stream.png":
                (reread,) = Folio.read(body).cells
                assert reread.rgba == cell.rgba
            (folder / name).write_bytes(body)
            result["files"][name] = sha256(body).hexdigest()
    (folder / "location.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main(args=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument(
        "--page-stream", action="store_true", help="Read a framed stream as one line of visual cells"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--field")
    source.add_argument("--field-image", type=Path)
    source.add_argument("--field-stream", type=Path)
    parser.add_argument("--face", choices=("sans", "serif"), default="sans")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New, private folder for the reply")
    args = parser.parse_args(args)
    import torch

    torch.set_num_threads(1)
    model = Reader.load(args.manifest, args.sha256, device="cpu")
    query = (
        args.field
        if args.field is not None
        else load_image(args.field_image or args.field_stream, args.field_stream is not None)
    )
    source = load_image(args.page, args.page_stream)
    record = export(model.read(query, source, args.face), args.out)
    print(json.dumps({k: record[k] for k in ("status", "position", "mass", "files")}))


if __name__ == "__main__":
    main()
