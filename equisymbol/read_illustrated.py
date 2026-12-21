"""Read a photographed request for historical forms and write the selected glyphs.

For an illustrated sequence only, use --policy local on the CPU. To keep
general reading on the same desk, choose --policy deferred with --serve.
"""

import argparse
import json
from pathlib import Path
from .reading import Segment, file_input
from .visual_dialogue import illustrated_reading as r


def weights():
    try:
        from .illustrated_release import POINTER_FIT
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install the published illustrated reader and its signed subject weights first."
        ) from exc
    return POINTER_FIT


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("--text", "--image", "--tokens", "--glyphs"):
        p.add_argument(name, dest="parts", action=Segment, metavar="VALUE")
    p.add_argument(
        "--out", type=Path, help="New directory for marks, crops and evidence"
    )
    p.add_argument("--policy", choices=("local", "joint", "deferred"), default="local")
    p.add_argument(
        "--edition",
        choices=("commons", "fit", "expanded"),
        default="commons",
        help="Public atlas or one of two separately installed editions",
    )
    p.add_argument("--folder", help="Local 8B checkpoint for a general reader")
    p.add_argument("--device", choices=("0", "1", "cpu"))
    p.add_argument("--serve", action="store_true")
    p.add_argument("--port", type=int)
    a = p.parse_args(argv)
    if a.policy == "local" and (a.folder or a.device not in (None, "cpu")):
        p.error("The local policy runs on CPU without a general language model")
    if a.serve:
        if a.parts or a.out or (a.port is not None and not 1024 <= a.port <= 65535):
            p.error("Choose a free user port and enter requests in the reading desk")
    elif a.port is not None or not a.parts or a.out is None or a.out.exists():
        p.error("Supply a question and a new directory with --out")
    if (
        a.parts
        and a.policy == "local"
        and len(a.parts) > 1
        and any(k == "--image" for k, _ in a.parts)
    ):
        p.error(
            "Supply a single picture of the request, or compose it with text and glyphs"
        )
    return a


def invoke(reader, a):
    question = [file_input(*it) for it in a.parts]
    out = reader.ask(*question)
    record = out.save(a.out)
    return dict(
        status=record["status"],
        title=record["title"],
        policy=reader.policy,
        language_model=record["model"]["called_general"],
        reverse=record["direction"]["reverse"],
        drawings=[row["label"] for row in record["rows"]],
        stop=record["stop"],
        glyphs=None if out.glyphs is None else str(a.out / "answer.eqg"),
        evidence=str(a.out / "reply.json"),
    )


def main(argv=None):
    a = arguments(argv)
    with r.opened(
        weights(),
        a.policy,
        a.edition,
        a.device or ("cpu" if a.policy == "local" else "0"),
        a.folder,
    ) as reader:
        if a.serve:
            from .illustrated_room import Room

            with Room(reader.reader, reader, a.port or 8199) as web:
                print(f"http://127.0.0.1:{web.server_port}/", flush=True)
                try:
                    web.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            print(json.dumps(invoke(reader, a), ensure_ascii=False))


if __name__ == "__main__":
    main()
