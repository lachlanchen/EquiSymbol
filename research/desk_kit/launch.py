"""Start the local desk from one verified installation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def open_app(cfg, device):
    import equisymbol
    import radial
    from equisymbol import study

    for src in (equisymbol.__file__, radial.__file__):
        Path(src).resolve().relative_to(Path.cwd())
    desk = cfg["desk"]
    app = study.workspace(
        argparse.Namespace(
            kind=desk["kind"],
            manifest=Path(cfg["model"]),
            sha256=cfg["weights_sha256"],
            device=device,
            cpu_proof=desk["cpu"] if device == "cpu" else None,
            long_proof=desk["long"],
            catalogue="training" if desk["catalogue"] else "off",
            composition=desk["writer"],
        )
    )
    if app.info["base_parameters"] != cfg["parameters"] or bool(app.info["composition"]) != bool(
        desk["writer"]
    ):
        app.close()
        raise ValueError("Unexpected count or composition mode")
    return app


def main(argv=None):
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = list(sys.argv[1:] if argv is None else argv)
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parent
    where = Path.cwd()
    if not args or args[0] in ("help", "--help", "-h"):
        print("Use python READER check [SHA256], serve, find, generate or compose.")
        print(
            "Example  python READER find --text 'The moon was bright.' --question 'What was bright?' --output reply"
        )
        print("Use --image PAGE.png or --packet ANSWER.eqg in place of --text.")
        print("Use --lookup with a local catalogue. Compose requires the illustrated writer.")
        print("The original open, read and write commands remain available for short pages.")
        return
    from installation import verify, main as ordinary

    op = args.pop(0)
    if op in ("check", "read", "write", "open", "fill"):
        return ordinary([op] + args)
    if op not in ("find", "generate", "compose", "serve"):
        raise ValueError("Unknown operation, run with --help")
    cfg, pin = verify(root)
    device = any(x in ("cuda:0", "--device=cuda:0") for x in args)
    if not device:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.chdir(root)
    try:
        if op == "serve":
            from equisymbol.study import Desk

            parser = argparse.ArgumentParser(
                description="Read a book on this computer.", allow_abbrev=False
            )
            parser.add_argument("--port", type=int, default=0)
            parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
        else:
            from equisymbol import desk_files

            parser = desk_files.parser(op)
        a = parser.parse_args(args)
        if op == "compose" and not cfg["desk"]["writer"]:
            parser.error("This edition has no illustrated writer")
        if getattr(a, "lookup", False) and not cfg["desk"]["catalogue"]:
            parser.error("This edition has no private catalogue. Supply a page directly.")
        if op != "serve" and not a.questions:
            parser.error("Include a question")
        app = open_app(cfg, a.device)
        try:
            if op == "serve":
                with Desk(app, a.port) as server:
                    print(json.dumps(app.info, ensure_ascii=False), flush=True)
                    print(server.url + "/study", flush=True)
                    try:
                        server.serve_forever()
                    except KeyboardInterrupt:
                        pass
            else:
                summary = desk_files.run(app, op, a, where, root, pin)
                print(json.dumps(summary, ensure_ascii=False))
        finally:
            app.close()
    finally:
        os.chdir(where)


if __name__ == "__main__":
    main()
