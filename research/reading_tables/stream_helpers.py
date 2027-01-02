"""Read the existing grid at the supplied source addresses."""

from equisymbol.reading_tables.stream import Table, grid
from equisymbol.letter_parts.port import show_pair


def written(pair, location):
    doc = show_pair(pair.eqr, "table", None)
    return Table(
        doc, grid(doc.text), dict(location, source=doc.record["eqr_sha256"]), {}
    )
