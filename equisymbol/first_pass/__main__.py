"""Open the full local application, preserving the ordinary CLI."""

import sys
from equisymbol.field_studio.__main__ import main
from .studio import factory

if __name__ == "__main__":
    sys.exit(main(factory=factory))
