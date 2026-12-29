"""Run the same public interactions with the shared GPU reader and writer."""

import sys
from .browser import trial


if __name__ == "__main__":
    trial(*sys.argv[1:])
