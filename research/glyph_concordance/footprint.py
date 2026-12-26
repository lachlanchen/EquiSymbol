"""One independent process, identical frozen input stream, no language model."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json
import sys

from equisymbol.visual_dialogue.glyph_concordance import Concordance
from equisymbol.visual_dialogue.compact_runs import Compact


def memory():
    """Linux VmHWM resets on exec even after a fork from a tensor process."""
    info = Path("/proc/self/status").read_text().splitlines()
    return {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in info
        if line.startswith(("VmRSS:", "VmHWM:")) and line.endswith("kB")
    }


def canonical(choices):
    # Original order, including all losing scores and witness offsets.
    return sha256(
        json.dumps(
            [row.record() for row in choices], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def convert(data):
    return tuple(bytes.fromhex(x) for x in data)


def read(path, expected):
    blob = Path(path).read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError("Different frozen inputs")
    cases = json.loads(gzip.decompress(blob))
    result = {}
    for k, rows in cases.items():
        pages = [convert(page) for page in rows["pages"]]
        queries = [(convert(q), tuple(v)) for q, v in rows["queries"]]
        assert len(queries) == 2 * len(pages)
        result[k] = (pages, queries)
    return result


def measure(path, expected, name):
    samples = read(path, expected)
    constructor = {"full": Concordance, "compact": Compact}[name]
    before = memory()
    t0 = perf_counter()
    tables = {k: constructor(pages) for k, (pages, _) in samples.items()}
    construction = perf_counter() - t0
    ready = memory()
    t0 = perf_counter()
    answers = [
        tables[k].select(q, v)
        for k, (_, queries) in samples.items()
        for q, v in queries
    ]
    search = perf_counter() - t0
    final = memory()
    return dict(
        mode=name,
        pin=expected,
        input=before,
        indexed=ready,
        after=final,
        encoded_bytes=sum(z.posts.encoded_bytes for z in tables.values())
        if name == "compact"
        else None,
        build_s=construction,
        lookup_s=search,
        calls=len(answers),
        result=canonical(answers),
    )


if __name__ == "__main__":
    print(json.dumps(measure(*sys.argv[1:])))
