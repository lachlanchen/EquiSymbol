"""Use the matched control weights with the same reading procedure."""

import sys
from .reading import main

if __name__ == "__main__":
    main(*sys.argv[1:], control=True)
