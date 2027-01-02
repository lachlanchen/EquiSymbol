"""Immutable local installation profile. Validate actual files at first use."""

import sys

from equisymbol.studio_ink import active

SPACES = None
WRITING = {}
DRAWINGS = None


def enable():
    """Configure a new process before its application choices are built."""
    current = sys.modules.get("equisymbol.studio_ink.desk")
    if current is not None and (
        set(current.MODES) != {"answer", "read", "translate", *WRITING}
        or ("spaces" in current.LAYOUTS) != bool(SPACES)
    ):
        raise RuntimeError(
            "Start a fresh Glyph Studio process to change the installation"
        )
    active.GAPS = SPACES
    active.WRITING = dict(WRITING)
