"""Immutable local installation profile. Validate actual files at first use."""

import sys

from equisymbol.studio_ink import active

SPACES = (
    "75c587c9554e6bcfc24c0255b731596febdf723ec7b3a935ad9bddb8c780f6bb",
    -14.616231918334961,
    -0.13261568546295166,
)
WRITING = {
    "work": "d6df07102b4b024499ce3f7b236afb2b23b37eacd4000a43e22ce958204797a0",
    "number": "abf929cf5e1cd7c64beda552643e4aad3aa9315acb11a99a4b29d6b353c0ea93",
}
DRAWINGS = "46aaf0f01399216f16114a3eeefe8a2e01808f87d4a1697c548bb1f49724a47c"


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
