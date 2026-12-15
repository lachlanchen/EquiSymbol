"""Separate alternate-print fit receipts from the pre-existing print.json material."""

from contextlib import contextmanager
import sys
from research.line_context import train

HOME = train.PUBLIC
DIRECTORY = HOME / "fits"


@contextmanager
def location(arm):
    if arm not in train.ARMS or train.PUBLIC != HOME:
        raise ValueError("Use one registered fit per process")
    # The module imports the original data directories as separate bindings.
    # Only the public destination of this fit changes.
    if arm != "repeat":
        train.PUBLIC = DIRECTORY
    try:
        yield
    finally:
        train.PUBLIC = HOME


def files(arm):
    with location(arm):
        return train.files(arm)


def verified(arm, pin):
    with location(arm):
        return train.verified(arm, pin)


def main(arm, material, browser):
    if arm == "repeat":
        raise ValueError("The original repeat fit has a separate command")
    DIRECTORY.mkdir(exist_ok=True)
    with location(arm):
        train.train(arm, material, browser)


if __name__ == "__main__":
    main(*sys.argv[1:])
