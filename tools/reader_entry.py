"""Resolve an offline reader beside its installation, keeping the caller's paths."""

import importlib
import os
from pathlib import Path
import sys

COMMANDS = {
    "paper": "paper_packets",
    "search": "paper_search",
    "volume": "volume_command",
    "lists": "list_page",
    "study": "follow_page",
}


# Some frozen readers also open relative assets from their training release.
# Convert only file arguments before entering that release. In particular a
# question may contain slashes, spaces or another argument's filename.
PATH_OPTIONS = frozenset({"--out", "--document", "--page", "--read", "--question-file"})
FLAGS = frozenset({"--answer", "--ids", "--compare", "--help", "-h"})
VALUES = frozenset(
    {
        "--passage",
        "--question-ids",
        "--text",
        "--ask",
        "--first",
        "--last",
        "--drop",
        "--network",
    }
)


def caller_paths(key, arguments, caller):
    result = []
    paper = key in {"paper", "search"}
    options = True
    rest = iter(arguments)

    def path(value):
        # Keep .. and symlink components for the operating system to resolve.
        if not value:
            raise SystemExit("Empty filename")
        return str(caller / value)

    for value in rest:
        option, equals, arg = value.partition("=")
        if options and value == "--":
            options = False
        elif options and option in PATH_OPTIONS | VALUES:
            if not equals:
                arg = next(rest, None)
                if arg is None or arg.startswith("--") or arg == "-h":
                    raise SystemExit(
                        f"{option} needs a value. Use {option}=... for a leading dash."
                    )
            if option in PATH_OPTIONS:
                arg = path(arg)
            value = option + "=" + arg
        elif options and value in FLAGS:
            pass
        elif options and value.startswith("--"):
            raise SystemExit(f"Unrecognized option {option}. Use the full option name.")
        elif paper:
            value = path(value)
            paper = False
        result.append(value)
    return result


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit("Expected one of " + ", ".join(COMMANDS))
    root = Path(__file__).resolve().parent.parent
    # Running by absolute filename keeps the caller's directory out of imports
    # even on Python 3.10. Use it only to interpret relative document paths.
    sys.path.insert(0, str(root))
    key = sys.argv.pop(1)
    sys.argv[0] = "ilm-" + key
    sys.argv[1:] = caller_paths(key, sys.argv[1:], Path.cwd())
    os.chdir(root)
    target = importlib.import_module("equisymbol." + COMMANDS[key])
    return target.main()


if __name__ == "__main__":
    raise SystemExit(main())
