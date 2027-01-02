"""Launch the offline visual reader and preserve its physical quotation trace."""

import argparse
import json
import sys


def choices(argv):
    from equisymbol.answer_runs import cli as base
    from .release import EXPAND

    av = list(sys.argv[1:] if argv is None else argv)
    aux = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    aux.add_argument(
        "--layout",
        choices=("rows", "columns"),
        help="Read across rows or look for two independent columns in a picture",
    )
    aux.add_argument(
        "--alphabet",
        choices=("standard", "expanded") if EXPAND else ("standard",),
        help="Writing shapes to use when asking the page writer",
    )
    if "--help" in av or "-h" in av:
        print("Picture options")
        aux.print_help()
        print()
    page_flags, rest = aux.parse_known_args(av)
    page, q, opt = base.parse(rest)
    if page is None and (page_flags.layout or page_flags.alphabet):
        aux.error("Choose the layout and writing shapes in the application")
    if page_flags.alphabet and (opt.mode != "answer" or opt.reader == "small"):
        aux.error("Use --alphabet only for a page quotation")
    return page, q, opt, page_flags


def main(argv=None):
    page, q, opt, flags = choices(argv)
    try:
        from equisymbol.phrase_ink.cli import replace
        from .desk import session

        full = (
            page is None
            or opt.mode == "translate"
            or (opt.mode == "answer" and opt.reader != "small")
        )
        with session(full) as unit:
            if page is None:
                from .server import serve

                serve(unit, opt.port, not opt.no_open)
                return 0
            result = unit.submit(
                page,
                opt.mode,
                q,
                reader=opt.reader,
                layout=flags.layout or "rows",
                alphabet=flags.alphabet,
                multiple=not opt.single,
                replace=replace(opt.replace) if opt.replace else None,
            )
            if opt.out:
                result.save(opt.out)
            print(
                json.dumps(
                    dict(
                        text=result.reply.text if result.reply else "",
                        trace=result.report,
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            if result.report.get("status") == "declined":
                return 0
            return (
                0
                if (
                    result.reply
                    and result.report["status"] != "limit"
                    and result.report.get("translation", {}).get("complete", True)
                )
                else 3
            )
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        print("EquiSymbol · " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
