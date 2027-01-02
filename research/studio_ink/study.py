"""Restore the public visual demonstrations from their independently pinned bytes."""

from pathlib import Path
import os
from io import BytesIO
from PIL import Image
import torch

from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts.port import show_pair
from research.visual_dialogue import common as c
from research.answer_runs import study as reading

R = Path("research/studio_ink")
E = Path("equisymbol/studio_ink")
A = c.BASE / "studio-ink"
W = c.HOME / "studio-ink"
PLAN = "35287f2a36e73c4116947a7ed18a463fabaaee65ffb9e12aa74fa5932f0b0dff"
MAP = "pictured-reading"
QUOTE = "answer-runs"
WRITE = "phrase-ink"
LETTERS = "letter-parts"
FIGURES = "local-glyphs"
PRIOR = {
    MAP: "bf9026780f88d45ee77964bcbc17a1b8dcc464a2d63fee2e7de0ace75d9149fd",
    QUOTE: "c3d5118b017e58ba8ed88d404e86ee21f723322fdd94c742d77ab62807bb2c81",
    WRITE: "5917b8408e0de6a71cbd7a69b07f07412c1b91b3fa71501d6ca8b012087134c0",
    LETTERS: "cd40f45978cab0a36374b0a67b052e2d2a1d2ff0989b819cc2bc747a65d5ea73",
    FIGURES: "e0a98e667e18a4c7f54357388e3f8f57880b7ecbcb2d2ba6d91ba6b7b27db08e",
}


def browser(k):
    return c.check(c.BASE / k / "browser.json", PRIOR[k])


def prior(k, path):
    x = c.read(browser(k))
    return c.check(
        c.BASE / k / "examples" / path,
        x["assets" if "assets" in x else "payload"][path],
    ).read_bytes()


def photo(data):
    with Image.open(BytesIO(data)) as im:
        return im.copy()


def drawings():
    raw = prior(FIGURES, "desktop-double-source.eqr")
    doc = show_pair(raw, "test", None)
    index = [i for i, x in enumerate(doc.text) if x == "\ufffc"]
    assert (
        len(index) == 2
        and doc.text.replace("\ufffc", "?") == "Press ? twice, then press ?."
    )
    cells = PairedStrip.loads(raw).reading.cells
    result = [cells[i] for i in index]
    assert result[0] != result[1]
    return result


def begin(stage, *files):
    start = c.start()
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not (A / (stage + ".json")).exists() and not W.stat().st_mode & 0o077
    assert int(c.cost(start)["memory.max"]) <= 14 << 30
    assert not torch.cuda.is_initialized() and torch.cuda.device_count() == 1
    assert "4090" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(
        min(0.9, (16 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
    )
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(1)
    prior_sources = [browser(k) for k in PRIOR]
    for k in PRIOR:
        src = c.read(browser(k))
        c.verify(src["bindings"])
    return start, c.pins(
        [
            *files,
            c.check(A / "protocol.md", PLAN),
            *prior_sources,
            *sorted(E.glob("*.py")),
            *sorted((E / "ui").glob("*")),
            "tools/ilm-unified",
            *sorted(Path("tests").glob("test_studio_ink*.py")),
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            "equisymbol/unified_ink/optics.py",
            "equisymbol/open_quote/model.py",
            "equisymbol/open_quote/pages.py",
            "equisymbol/open_quote/pen.py",
            "equisymbol/reading_spaces/vision.py",
            "equisymbol/reading_spaces/gap.py",
            "equisymbol/written_numbers/forms.py",
        ]
    )


def finish(stage, t, bindings, meter, **fields):
    board = reading.earlier.energy.measure(meter)
    c.verify(bindings)
    size = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    cost = c.cost(t)
    assert (
        size < 1 << 30 and int(cost["memory.swap.peak"]) == 0 and cost["wall_s"] < 5400
    )
    assert board["allocated"] < 16 << 30
    path = A / (stage + ".json")
    digest = c.save(
        path,
        dict(
            verified=True,
            stage=stage,
            cost=cost,
            board=board,
            storage=size,
            bindings=bindings,
            **fields,
        ),
    )
    assert c.read(path, digest)["verified"]
    print(stage, digest, flush=True)
