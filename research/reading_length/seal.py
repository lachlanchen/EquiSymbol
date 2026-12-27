"""Verify all native responses on both panels before joining answers."""

import sys
from research.reading_on import seal
from . import study as z, release
from .study import o


def main(pin):
    t, bound = z.begin(
        "seal",
        z.R / "seal.py",
        o.R / "seal.py",
        z.path("write"),
        o.path("roster"),
        *release.INTERNAL,
    )
    seal.deliver(pin, t, bound, study=z, restore=release.restore)


if __name__ == "__main__":
    main(*sys.argv[1:])
