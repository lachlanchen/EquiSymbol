"""Print reader command with an optional camera for decomposed letters."""

import argparse
import json
import sys
from equisymbol.pictured_reading import cli as ordinary


def main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    aux = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    aux.add_argument("--layout", choices=("rows", "columns", "letters"))
    if "-h" in values or "--help" in values:
        print(
            "Use --layout letters for the experimental accented Latin camera with --mode read or a question."
        )
        return ordinary.main(values)
    opt, commands = aux.parse_known_args(values)
    if opt.layout and opt.layout != "letters":
        return ordinary.main(values)
    page, question, settings, extra = ordinary.choices(commands)
    if page is not None and not opt.layout:
        return ordinary.main(values)
    if page is None and opt.layout:
        aux.error("Choose the letter camera in the application")
    if page is not None and (
        settings.mode == "translate" or settings.reader == "small" or extra.alphabet
    ):
        aux.error("Choose --mode read or supply a question for the letter camera")
    try:
        from .desk import session

        with session(page is None or settings.mode == "answer") as unit:
            if page is None:
                from .server import serve

                serve(unit, settings.port, not settings.no_open)
                return 0
            result = unit.submit(page, settings.mode, question, layout="letters")
            if settings.out:
                result.save(settings.out)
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
            return 3 if result.report["status"] == "limit" else 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        print("EquiSymbol · " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
