"""Verify six visual coordinates on all available candidate ranges. No relevance labels."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import sys
from equisymbol import ILM
from radial.ilm.evidence import Selection
from radial.ilm.quotation import quote, deliver
from radial.stream_horizon import Span
from radial.stream_folio import Folio
from research import prepare_ilm_evidence as source

HOME = source.HOME / "quotation"
RESULT = HOME / "result.json"
FILES = [
    "radial/ilm/quotation.py",
    "tests/test_ilm_quotation.py",
    "radial/stream_horizon.py",
    "radial/stream_edges.py",
    "radial/stream_scroll.py",
    "radial/stream_scroll_input.py",
    "radial/stream_folio.py",
    "radial/ilm/evidence.py",
    "radial/ilm/language.py",
    "research/check_ilm_quotation.py",
]


def main(pin, plan):
    start = perf_counter()
    root = source.cpu()
    assert __debug__ and source.sha(HOME / "protocol.md") == plan and not RESULT.exists()
    forms = ILM()
    total = Counter()
    for r, _, p in source.inputs(pin):
        total["questions"] += 1
        if r["status"] != "ok":
            assert p is None
            total["omitted"] += len(r["bounds"])
            total["no_page"] += 1
            continue
        tape = forms.stream(p)
        assert len(tape) == len(p) and tape.cells == p.cells and tape.projection.text is None
        total["pages"] += 1
        for a, b in r["bounds"]:
            n = b - a
            orig = Folio(p.cells[a:b])
            choice = Selection.extract(p, Span(a, n))
            forward = deliver(tape, choice)
            x = quote(tape, a, b)
            assert x == forward and x.visual == orig
            assert x.projection.text is None and x.stop == "edge"
            assert [h["position"] for h in x.origin] == list(range(a, b))
            assert all(tape.cells[t["position"]] == g for t, g in zip(x.origin, orig.cells, strict=True))
            # 31 flipped bits per 128-bit field. Vary their placement across examples.
            buf = bytearray(x.copy.packet)
            for axis in range(6):
                for j in range(31):
                    idx = (j * 37 + total["sentences"] + axis * 5) % 128
                    buf[axis * 16 + idx // 8] ^= 1 << (idx % 8)
            y = replace(x.copy, packet=bytes(buf)).apply(tape)
            assert y.corrections == (31,) * 6 and replace(y, corrections=(0,) * 6) == x
            total["sentences"] += 1
            total["glyphs"] += n
            total["long"] += int(n > 96)
            total["longest"] = max(total["longest"], n)
            total["corrected_bits"] += 186
    assert total["questions"] == 296 and total["sentences"] + total["omitted"] == 2733
    cost = source.receipt(root, start)
    assert cost["seconds"] < 900 and cost["swap_bytes"] == 0 and cost["peak_bytes"] <= 5 << 30
    source.write(
        RESULT,
        dict(
            source=pin, plan=plan, code={f: source.sha(Path(f)) for f in FILES}, totals=total, cost=cost
        ),
    )
    print(source.sha(RESULT), dict(total), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
