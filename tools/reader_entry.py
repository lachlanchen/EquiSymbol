"""Resolve an offline reader beside its installation, keeping the caller's paths."""

import importlib
from pathlib import Path
import sys

COMMANDS = {
    "paper": "paper_packets",
    "search": "paper_search",
    "volume": "volume_command",
    "lists": "list_page",
    "study": "follow_page",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit("Expected one of " + ", ".join(COMMANDS))
    root = Path(__file__).resolve().parent.parent
    # Running by absolute filename keeps the caller's directory out of imports
    # even on Python 3.10. Use it only to interpret relative document paths.
    sys.path.insert(0, str(root))
    key = sys.argv.pop(1)
    sys.argv[0] = "ilm-" + key
    target = importlib.import_module("equisymbol." + COMMANDS[key])
    return target.main()


if __name__ == "__main__":
    raise SystemExit(main())
