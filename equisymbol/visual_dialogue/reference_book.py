"""Private interactive edition, including the supplementary character catalogue.

For product use and browser comparisons only. Training uses volume.library().
"""

from contextlib import contextmanager
from hashlib import sha256
import json

from .characters import Characters
from . import volume

RECEIPT = volume.BASE / "evidence/stream-v1/visual-dialogue/reader.json"
PRIOR = "b3288d846106ab929db6b1b770809a8fcc498d88fb98c659023d676244e929dd"


@contextmanager
def open_book():
    data = RECEIPT.read_bytes()
    if sha256(data).hexdigest() != PRIOR:
        raise ValueError("Expected the tested interactive edition")
    digest = json.loads(data)["edition"]["characters"]
    with volume.library() as basic:
        book = Characters.open(basic, digest)
        try:
            yield book
        finally:
            book.extra.close()
