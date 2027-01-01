"""Use the same local session, with one extra operation for each qualifying order."""

import json
import os
from pathlib import Path
import subprocess
import sys
from hashlib import sha256

from equisymbol.following_ink import desk, cli
from equisymbol.following_ink.runtime import DEFAULT, STUDY

HERE = Path(__file__).resolve().parent
RELEASE = STUDY.parent / "reading-order"
APP = RELEASE / "installed.json"
CONTROL = HERE / "compare.js"


def ui(allowed):
    if (
        not allowed
        or len(set(allowed)) != len(allowed)
        or set(allowed) - {"page", "quote"}
    ):
        raise ValueError("Expected at least one verified reading order")
    marker = b"__ORDERS_ALLOWED__"
    content = CONTROL.read_bytes()
    if content.count(marker) != 1:
        raise ValueError("Unrecognized reading menu")
    return (
        desk.assemble()
        + b"\n"
        + content.replace(marker, json.dumps(list(allowed)).encode())
    )


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unrecognized application component")
    return json.loads(data)


def options():
    installed = json.loads(APP.read_bytes())
    receipt = checked(RELEASE / "browser.json", installed["browser"])
    config = checked(RELEASE / "audit.json", receipt["audit"])
    spec = json.loads(DEFAULT.read_bytes())
    allow = [name for name in ("page", "quote") if config["decision"]["eligible"][name]]
    if (
        not allow
        or receipt["enabled"] != allow
        or not receipt["verified"]
        or not config["verified"]
        or not receipt["checked"]
        or receipt["writer"] != spec["weights"]
        or not spec["eligible"]
        or receipt["ui_sha256"] != sha256(ui(allow)).hexdigest()
    ):
        raise ValueError("The reader and writer have not been evaluated together")
    return allow


class Local(desk.Local):
    def __init__(self, studio, allowed, port=0):
        blob = ui(allowed)
        super().__init__(studio, port)
        self.script = blob


def main(argv=None):
    page, _, opt = cli.parse(argv)
    if page is not None or not APP.is_file():
        return cli.main(argv)
    try:
        import torch

        torch.set_num_threads(1)
        enabled = options()
        with cli.session(
            requested=os.environ.get("EQUISYMBOL_WRITER_DEVICE", "auto")
        ) as work:
            with Local(work, enabled, opt.port) as server:
                url = server.url + "/"
                print(
                    "EquiSymbol · Read & Write   " + url + "\nUse Ctrl+C to close.",
                    flush=True,
                )
                if not opt.no_open:
                    try:
                        subprocess.Popen(
                            ["xdg-open", url],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    except OSError:
                        print(
                            "Open the address above on this computer.", file=sys.stderr
                        )
                server.serve_forever(0.3)
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
        print("EquiSymbol · " + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
