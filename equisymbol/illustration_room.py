"""Open the book, page, writing and illustration views on one local CPU service."""

import json
from pathlib import Path

from . import see, ink_studio
from . import excerpt_desk as desk


def verified(pin, *, experimental=False):
    raw = desk.core.checked(desk.E / "browser.json", pin)
    card = json.loads(raw)
    root = desk.core.BASE
    for path, digest in card["bindings"].items():
        part = Path(path)
        if part.is_absolute() or ".." in part.parts:
            raise ValueError("Unexpected asset name")
        desk.core.checked(root / part, digest)
    stats = card["checked"]
    if (stats["fresh"], stats["prior"], stats["downloads"]) != (60, 16, 3):
        raise ValueError("Incomplete browser comparison")
    model, about = desk.load(card["result"], experimental)
    if about != card["reader"]:
        raise ValueError("The browser comparison used a different release")
    return model, about


def main(argv=None):
    parser = see.service.study.parser()
    parser.description = __doc__
    parser.add_argument("--writing-decision")
    parser.add_argument("--writing-interface")
    parser.add_argument(
        "--illustrations", required=True, help="SHA-256 of paired-ink/browser.json"
    )
    parser.add_argument(
        "--example",
        type=Path,
        help="Optional local scan to serve as the example on this port",
    )
    parser.add_argument(
        "--experimental",
        action="store_true",
        help="Also allow inspection of a research checkpoint that missed a quality threshold",
    )
    opt = parser.parse_args(argv)
    if opt.device != "cpu" or bool(opt.writing_decision) != bool(opt.writing_interface):
        parser.error("Use CPU and specify both writing digests or neither")
    binding = (
        ink_studio.release(opt.writing_decision, opt.writing_interface)
        if opt.writing_decision
        else None
    )
    example = desk.exchange.raw(opt.example, 24 << 20) if opt.example else None
    workspace = see.service.workspace(opt)
    try:
        editor = ink_studio.Workspace(workspace, binding) if binding else workspace
        reader, about = verified(opt.illustrations, experimental=opt.experimental)
        book = see.Pages(workspace, editor=editor)
        with see.service.study.Desk(
            desk.Excerpts(reader, about, book), opt.port
        ) as serve:
            if binding:
                ink_studio.attach(serve)
            see.attach(serve, bool(binding))
            desk.mount(serve, example)
            print(serve.url + "/excerpts", flush=True)
            serve.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        workspace.close()


if __name__ == "__main__":
    main()
