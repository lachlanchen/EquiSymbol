"""Keep the source-addressed book assessment out of subsequent generic intake."""
import json

from research.chat_assets import checksum
from research.vision_data import atom, digest
from research.vision_intake import BOOK_RESERVATION, normalized_key
from research.vision_reference_books import LOCAL, OUT


def main():
    prep = json.loads((OUT / "preparation.json").read_text())
    path = LOCAL / "reference-books/formation-test.jsonl"
    if checksum(path) != prep["test"]:
        raise ValueError("Book assessment roster changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    aliases = set()
    for row in rows:
        name = row["family"]
        aliases.add(name)
        aliases.update("formation/" + char for char in name.removeprefix("formation/"))
    atom(BOOK_RESERVATION, dict(
        source=prep["test"], count=len(rows),
        questions=sorted({normalized_key(r[k]) for r in rows for k in ("probe", "prompt")}),
        answers=sorted({normalized_key(r["answer"]) for r in rows}),
        families=sorted({digest(("declared-family/" + name).encode()) for name in aliases}),
    ))


if __name__ == "__main__":
    main()
