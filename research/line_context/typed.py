"""Read the canonical questions once. No book or gold address enters this selection."""

from time import perf_counter
import sys

from equisymbol.library import library, POINTER, HERE
from radial.ilm.paper import BookInput
from radial.stream_deictic import LIMIT
from research.line_context import screens as data

from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import receipt, cpu

BROWSER = "5946e712a100c1fa1b536b805fd91f73a0d41d1539c55aa448ae7d8ddc401a15"
TYPED = data.LOCAL / "canonical.jsonl.gz"
NOTE = data.PUBLIC / "canonical.json"


def binding(browser):
    if (
        not browser
        or browser != BROWSER
        or sha(data.BROWSER) != browser
        or sha(HERE / "subject.safetensors") != POINTER
    ):
        raise ValueError("Expected the original browser cohort and question pointer")
    return dict(
        registration=data.PLAN,
        cohort=browser,
        subject=POINTER,
        script=sha(__file__),
        code={
            f: sha(f)
            for f in (
                "radial/ilm/library.py",
                "equisymbol/library.py",
                "radial/stream_deictic.py",
                "research/line_context/screens.py",
            )
        },
    )


def main(browser):
    t = perf_counter()
    root = cpu()
    assert not TYPED.exists() and not NOTE.exists()
    bound = binding(browser)
    roster = data.load(browser)
    eye = library(lambda _: None)
    layer = BookInput("trained")
    records = []
    for j, (row, text) in enumerate(data.text_inputs()):
        query = layer.stream(text).blind()
        assert len(query) <= LIMIT and query.fingerprint == row["visual"]
        assert all(roster["cases"][2 * j + k]["visual"] == query.fingerprint for k in (0, 1))
        selection = eye.select(query)
        records.append(dict(**row, reference=selection.record()))
    assert len(records) == 1024
    digest = save_rows(TYPED, records)
    cost = receipt(root, t)
    assert (
        cost["seconds"] < 2700
        and not cost["swap_bytes"]
        and len(list(load_rows(TYPED, digest))) == len(records)
    )
    write(NOTE, dict(bindings=bound, count=len(records), outputs=digest, cost=cost))
    print(sha(NOTE), cost, flush=True)


def selections(pin):
    if not pin or sha(NOTE) != pin:
        raise ValueError("Expected the signed canonical control")
    info = read(NOTE)
    assert info["bindings"] == binding(BROWSER) and info["count"] == 1024
    return load_rows(TYPED, info["outputs"])


if __name__ == "__main__":
    main(*sys.argv[1:])
