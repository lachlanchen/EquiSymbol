"""The model sees only the anonymous glyphs in the training questions."""

from collections import Counter
from time import monotonic
import sys

from equisymbol.visual_dialogue import reading, prompt, glyph_concordance as glyphs
from equisymbol.visual_dialogue.question_likelihood import Language
from research.visual_dialogue import common as c, corpus
from . import study as s


def samples(items):
    for i in range(0, len(items), 2):
        a, b = items[i : i + 2]
        if a["task"] not in ("reading", "book"):
            continue
        assert a["pair"] == b["pair"] == i // 2
        assert a["page"] == b["page"] and a["task"] == b["task"]
        for j, row in enumerate((a, b)):
            assert row["slot"] == j
            marks = glyphs.shapes(reading.spelled(prompt.drawable(row["question"])))
            assert marks
            yield {"pair": i // 2, "slot": j, "marks": [k.hex() for k in marks]}


def open_training(pin):
    for r in c.consume(s.QUERIES, pin):
        yield tuple(bytes.fromhex(v) for v in r["marks"])


def main():
    t = s.begin("fit")
    bindings = s.bind(
        s.R / "fit.py",
        c.R / "corpus.py",
        c.E / "training.json",
        s.base.R / "project.py",
        c.M / "reading.py",
        c.M / "glyph_concordance.py",
        c.M / "prompt.py",
        "radial/stream_folio.py",
        "radial/stream_actions.py",
        "radial/stream_raster.py",
        "radial/ilm/tokens.py",
        "radial/stream_tape.py",
        "models/glyph-stream/bytes.json",
        "models/glyph-stream/tiles/manifest.json",
        "models/glyph-stream/tiles/palette.bin",
    )
    assert not s.STATE.exists() and not s.QUERIES.exists()
    ready = monotonic()
    ledger = c.rows(s.QUERIES, samples(corpus.training(s.old.TRAIN)))
    rendered = monotonic()
    q = list(open_training(ledger))
    assert len(q) == 11264
    language = Language.fit(q)
    state = c.install(s.STATE, language.dump)
    fitted = monotonic()
    restored = Language.load(c.check(s.STATE, state))
    assert language.alphabet == restored.alphabet and language.counts == restored.counts
    assert language.counts[()] == sum(map(len, q))
    sizes = Counter(map(len, language.counts))
    assert sum(1 for g in language.counts if len(g) == 1) == len(language.alphabet)
    s.publish(
        "fit",
        t,
        bindings,
        train=s.old.TRAIN,
        questions=ledger,
        model=state,
        bytes=s.STATE.stat().st_size,
        examples=len(q),
        marks=language.counts[()],
        alphabet=len(language.alphabet),
        types=dict(sizes),
        render_s=rendered - ready,
        fit_and_save_s=fitted - rendered,
        restore_check_s=monotonic() - fitted,
    )


if __name__ == "__main__":
    assert len(sys.argv) == 1
    main()
