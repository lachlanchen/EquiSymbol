"""Pin four evaluation files. This module never requests answer or OCR fields."""

from pathlib import Path
import json
from hashlib import sha256

import pyarrow.parquet as pq

from . import fetch

PIN = "50af30486f7ac7021912fa1c0ca19686c52faa3013745efb5e9786fb160d5e2b"
SOURCE = fetch.SOURCE.parent / "InfographicVQA"
META = Path("evidence/stream-v1/reading-field/infographics.json")
FIELDS = ("questionId", "question", "image", "data_split")


def official():
    data = META.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Wrong input manifest")
    return json.loads(data)


def shards():
    meta = official()
    for name, f in meta["files"].items():
        p = SOURCE / name
        fetch.verify(p, f)
        yield p


def obtain():
    release = official()
    root = (
        "https://huggingface.co/datasets/{source}/resolve/{revision}/{subdir}/".format(
            **release
        )
    )
    SOURCE.mkdir(exist_ok=True, parents=True)
    for name, f in release["files"].items():
        target = SOURCE / name
        if not target.exists():
            temp = target.with_suffix(".part")
            n = f["size"]
            with temp.open("wb") as stream:
                for first in range(0, n, fetch.CHUNK):
                    stream.write(
                        fetch.readpart(
                            root + name, first, min(n, first + fetch.CHUNK), n
                        )
                    )
            fetch.verify(temp, f)
            temp.rename(target)
        fetch.verify(target, f)
        with pq.ParquetFile(target) as table:
            size = sum(
                table.metadata.row_group(j).column(i).total_uncompressed_size
                for j in range(table.num_row_groups)
                for i in range(table.metadata.num_columns)
                if table.metadata.row_group(j).column(i).path_in_schema == "image.bytes"
            )
            print(name, table.metadata.num_rows, size, flush=True)


if __name__ == "__main__":
    obtain()
