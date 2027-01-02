"""Use the matched control weights with the same pack procedure."""

import sys
from .pack import main

if __name__ == "__main__":
    main(*sys.argv[1:], control=True)
