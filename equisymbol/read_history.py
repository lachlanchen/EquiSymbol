"""Ask about one written character and return its historical forms as original glyphs.

Use --policy local for CPU reading. With --policy deferred only the question of
ordering goes to the 8B visual reader. Both use the same heading and caption layers.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from .reading import Segment
from .read_illustrated import invoke
from .visual_dialogue import history_reader as net


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("text", "image", "tokens", "glyphs"):
        parser.add_argument("--" + name, dest="parts", action=Segment, metavar="VALUE")
    parser.add_argument(
        "--out", type=Path, help="New folder for the ink and source trace"
    )
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--policy", choices=("local", "deferred"), default="local")
    parser.add_argument(
        "--edition", choices=("commons", "fit", "expanded"), default="commons"
    )
    parser.add_argument(
        "--folder", type=Path, help="Local Qwen3-VL-8B-Instruct installation"
    )
    parser.add_argument("--device", choices=("0", "1", "cpu"))
    a = parser.parse_args(argv)
    if a.policy == "local" and (a.folder is not None or a.device not in ("cpu", None)):
        parser.error("Local mode only uses the CPU")
    if a.serve:
        if (
            a.parts
            or a.out is not None
            or (a.port is not None and not 1024 <= a.port <= 65535)
        ):
            parser.error("Choose an unused local port")
    elif not a.parts or a.port is not None or a.out is None or a.out.exists():
        parser.error("Supply one question and a new output folder")
    return a


def main(argv=None):
    a = options(argv)
    with net.opened(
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
            print(json.dumps(invoke(reader, a), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
