"""Expose the extra writing operation only with the tested local assets."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from PIL import Image
from equisymbol.following_ink import cli
from equisymbol.following_ink.runtime import ASSETS, STUDY
from equisymbol.reading_order import application as bridge
from . import desk

ROOT = STUDY.parent / "local-glyphs"
CURRENT = ROOT / "installed.json"


def release(original, allowed):
    path = ASSETS / "local-glyphs" / "frame.safetensors"
    check = json.loads(CURRENT.read_bytes())
    receipt = bridge.checked(ROOT / "browser.json", check["browser"])
    quality = bridge.checked(ROOT / "audit.json", receipt["audit"])
    fitted = bridge.checked(ROOT / "fit.json", receipt["fit"])
    digest = fitted["files"][path.name]
    if not (
        receipt["verified"]
        and quality["advance"]
        and receipt["eligible"]
        and fitted["weights"] == original.writer.sha
        and receipt["ui"] == sha256(desk.ui(allowed)).hexdigest()
        and digest == receipt["frame"]
    ):
        raise ValueError("This local alphabet does not match the active writer")
    return desk.Studio(original, desk.weight(original.writer, path, digest), digest)


def parse(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--items",
        action="store_true",
        help="Preserve fields in one short English message",
    )
    parser.add_argument(
        "--drawing",
        action="append",
        type=Path,
        help="Insert this picture at {1}, the next at {2} and so on",
    )
    selected, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print("Temporary alphabet options for short translations")
        print(parser.format_help().split("options:")[-1].strip() + "\n")
    return selected, rest


def command(selected, page, opt, work):
    if page is None or opt.mode != "translate" or opt.replace is not None:
        raise ValueError("Supply a short message with --text or --file")
    if isinstance(page, Path) and page.suffix.lower() == ".txt":
        if page.stat().st_size > 65536:
            raise ValueError("Use a short text file")
        page = page.read_text(encoding="utf-8")
    if selected.drawing:
        if len(selected.drawing) > 8:
            raise ValueError("Use at most eight drawings")
        photos = []
        for path in selected.drawing:
            with Image.open(path, formats=("PNG", "JPEG", "WEBP", "BMP")) as image:
                if max(image.size) > 512:
                    raise ValueError("Use drawings up to 512 pixels on a side")
                photos.append(image.copy())
        page = desk.attach(work.writer.ink, page, photos)
    response = work.submit(page, "items")
    if opt.out:
        response.save(opt.out)
    print(
        json.dumps(
            dict(
                text=response.reply.text if response.reply else "",
                trace=response.report,
            ),
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    t = response.report["translation"]
    return 0 if t["complete"] and t["consistent"] else 1


def main(argv=None):
    selected, rest = parse(sys.argv[1:] if argv is None else argv)
    inline = selected.items or selected.drawing
    page, _, opt = cli.parse(rest)
    if not inline and (page is not None or not CURRENT.is_file()):
        return bridge.main(rest)
    try:
        if not CURRENT.is_file():
            raise ValueError("No verified temporary alphabet is installed")
        import torch

        torch.set_num_threads(1)
        allowed = bridge.options() if bridge.APP.is_file() else []
        with cli.session(
            requested=os.environ.get("EQUISYMBOL_WRITER_DEVICE", "auto")
        ) as original:
            work = release(original, allowed)
            if inline:
                return command(selected, page, opt, work)
            with desk.Local(work, allowed, opt.port) as service:
                url = service.url + "/"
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
                service.serve_forever(0.3)
    except KeyboardInterrupt:
        return 0
    except (ValueError, KeyError, RuntimeError, TypeError, OSError) as err:
        print("EquiSymbol · " + str(err), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
