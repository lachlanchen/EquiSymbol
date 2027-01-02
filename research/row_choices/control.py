"""Fit the original two-way assignment term from the common state."""

import sys
from .fit import main

if __name__ == "__main__":
    main(*sys.argv[1:], control=True)
