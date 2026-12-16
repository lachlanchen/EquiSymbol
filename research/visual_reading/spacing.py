"""Preserve the width of supported blank separators as one anonymous glyph.

The original, signed paragraph printer must still reject an empty page.
Entrypoints that replay the independent page cohort run in a fresh process
with this version of the separated-input adapter.
"""

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys

from . import emit as e

ROOT = e.STUDIES["new"].public
CHECK = ROOT / "spacing.json"
NOTE = ROOT / "spacing.md"
SOURCE = Path("research/visual_reading/spacing.py")
FIRST = "6725efa95dfda3da8d1e523040d48b17bf0e6da015902cc1760173586ad73255"


class SeparatedPress(e.large.Press):
    def mark(self, char, lang):
        if char.isspace() and char not in self.case.tiles.table:
            tile = self.fonts[lang].stamp(char)
            if tile is not None and not tile.paint.size:
                return self.case.cell(" ").anonymous()
        return super().mark(char, lang)


def enrollment(study):
    if study.tag != "new":
        return _stock(study)
    press = SeparatedPress()
    press.fonts = {k: e.r.Print(k) for k in e.r.FONTS}
    return press, e.r.inputs(e.q.SOURCE), e.q.images()


_stock = e.enrollment


@contextmanager
def separated():
    """Change just the supplied-glyph dependency of this single-process replay."""
    if e.enrollment is not _stock:
        raise RuntimeError("Nested printer selection")
    try:
        e.enrollment = enrollment
        yield
    finally:
        e.enrollment = _stock


def bindings():
    return dict(
        first_log=FIRST,
        source=e.q.SOURCE,
        plan=e.sha(e.q.OUT),
        code={
            str(path): e.sha(path)
            for path in (
                SOURCE,
                NOTE,
                Path(e.__file__).relative_to(Path.cwd()),
                Path(e.large.__file__).relative_to(Path.cwd()),
            )
        },
    )


def check():
    if CHECK.exists() or e.sha(".local/stream-v1/equisymbol-visual-reading-emit.log") != FIRST:
        raise ValueError("Original attempt or receipt changed")
    study = e.STUDIES["new"]
    press, docs, photos = enrollment(study)
    counts = e.Counter()
    for row, meta in zip(docs, photos, strict=True):
        assert row["id"] == meta["id"]
        tape, prompts, im, layout = press.item(row)
        assert len(tape) == len(layout) == len(row["passage"])
        assert [len(q) for q in prompts] == list(map(len, row["questions"]))
        for view in study.views:
            assert sha256(e.r.encode(im, view)).hexdigest() == meta[view]
            counts[view] += 1
        lang = row["key"][:2]
        for s in [row["passage"], *row["questions"]]:
            counts["cells"] += len(s)
            for c in set(s):
                if c.isspace() and c not in press.case.tiles.table:
                    tile = press.fonts[lang].stamp(c)
                    assert tile is not None and tile.advance > 0 and not tile.paint.size
                    assert press.mark(c, lang) == press.case.cell(" ").anonymous()
                    counts["additional_blanks"] += s.count(c)
                else:
                    assert press.mark(c, lang) is super(SeparatedPress, press).mark(c, lang)
        counts["questions"] += len(prompts)
        counts["documents"] += 1
    assert counts["documents"] == 512 and counts["questions"] == 1024
    e.write(CHECK, dict(bindings=bindings(), counts=dict(counts)))
    print(dict(counts), e.sha(CHECK), flush=True)


def main(name, *args):
    if not __debug__:
        raise ValueError("Require assertions")
    if name == "check":
        return check()
    signature, *params = args
    if e.sha(CHECK) != signature or e.read(CHECK)["bindings"] != bindings():
        raise ValueError("Require externally verified printer and all input checks")
    program = import_module("research." + name)
    with separated():
        program.main(*params)
    if name == "visual_reading.emit" and params[0] == "new":
        doc = e.STUDIES["new"].freeze
        output = ROOT / "spacing-release.json"
        if output.exists():
            raise FileExistsError(output)
        e.write(output, dict(spacing=signature, inputs=params, native=e.sha(doc)))
        print("spacing release", e.sha(output), "native", e.sha(doc), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
