"""From the actual saved packets back to the pictured page and the reader's inputs."""

from contextlib import ExitStack
from zipfile import ZipFile
from collections import Counter

from research.open_reading import grade as g, emit as f, reserve as ro
from . import study as s, reserve, inventory, emit
from .study import c, old

CODE = [
    s.R / "inspect_ink.py",
    s.R / "emit.py",
    s.R / "reserve.py",
    s.R / "inventory.py",
    *inventory.FILES,
    old.R / "emit.py",
    old.R / "grade.py",
    old.R / "reserve.py",
    "equisymbol/open_reading/observations.py",
    "equisymbol/paired_stream.py",
    "radial/stream_folio.py",
    "radial/stream_exchange.py",
]


class Physical(g.Ink):
    def __init__(self, panel, images, answers, forms=None):
        super().__init__(panel, images, answers)
        self.language = self.index.copy()
        self.forms = forms
        if forms is not None:
            added = sorted(forms.new.values(), key=forms.codes.__getitem__)
            self.letters.extend(added)
            self.index = {x: i for i, x in enumerate(self.letters)}
            assert len(self.letters) == len(self.index) == len(forms.codes) + 1
        self.altered = Counter()

    def verify(self, rec, page, q):
        rec["count"], rec["literal"] = self.check(rec, page, q)
        if self.forms is None:
            return
        captured = rec["inputsSeen"]
        if captured is None:
            assert rec["status"] == "unavailable"
            return
        assert len(captured) == 2
        for side, offered in zip(("p", "q"), captured, strict=True):
            text = rec[side]["text"]
            transformed = self.forms.body(text) if rec["mapped"] else text
            assert offered == [self.language.get(v, 95) for v in transformed]
            if transformed != text:
                self.altered["surfaces"] += 1
                self.altered["cells"] += sum(
                    x != y for x, y in zip(text, transformed, strict=True)
                )
        if rec["status"] == "chosen":
            assert rec["reused"] is True
            self.altered["reopened"] += 1


def inspect(out, layout):
    base = old.read("outputs", out["original"])
    model = s.read("export", out["export"])
    first = old.read("export", s.EXPORTED)
    assert out["sha"] == model["model"]["sha"]
    assert out["engine"] == model["parts"]["engine"]
    assert out["base"] == base["sha"] == model["base"]["sha"]
    assert (
        model["reader"] == first["reader"]
        and model["reservation"] == out["reservation"]
    )
    primary = layout["retained"][0]
    extra = layout["tc"][0]
    forms = inventory.validate(c.read(s.file(extra, reserve.FORMS)))
    records = iter(s.rows(out, emit.LOG))
    seen = set()
    summary = Counter()
    found = {}
    with ZipFile(s.file(out, emit.INK)) as packets:
        for updated, key, source, rows in emit.survey(layout):
            with ZipFile(source) as images:
                check = Physical(primary, images, packets, forms)
                for page, task in emit.tasks(rows, key, updated):
                    rec = next(records)
                    assert all(rec[k] == v for k, v in task.items())
                    check.verify(rec, page, page["items"][task["side"]])
                    index = task["subject"], task["pid"], task["side"], task["mode"]
                    assert index not in found
                    found[index] = rec
                    summary["answer_cells"] += rec["count"]
                    summary["literal"] += rec["literal"]
                    summary[rec["status"]] += 1
                seen.update(check.checked)
                summary.update(check.altered)
                check.image.cache_clear()
        assert next(records, None) is None
        assert summary["reopened"] == summary["chosen"] == out["counts"]["chosen"]
        assert (
            summary["chosen"] + summary["unavailable"] == out["expected"] == len(found)
        )
        assert set(packets.namelist()) == {k + ".eqr" for k in seen}
        assert len(packets.namelist()) == len(seen) == out["packets"]
    # Carry forward only the original print condition. Check its release again.
    original = iter(old.rows(base, f.LOG))
    panel, pages, store = layout["retained"]
    with ExitStack() as stack:
        a = stack.enter_context(ZipFile(old.file(base, f.INK)))
        b = stack.enter_context(ZipFile(store.file(panel, ro.PAGES)))
        check = Physical(primary, b, a)
        for p in pages:
            for arm in old.FORMS:
                for side in (0, 1):
                    case = f.address(p, side, arm)
                    rec = next(original)
                    assert all(rec[k] == v for k, v in case.items())
                    if arm != "print":
                        continue
                    check.verify(rec, p, p["items"][side])
                    k = p["lang"], p["pid"], side, "original"
                    assert k not in found
                    found[k] = rec
                    summary["control_cells"] += rec["count"]
                    summary["control_cases"] += 1
        assert next(original, None) is None
        check.image.cache_clear()
    assert summary["control_cases"] == 2 * len(pages)
    return found, summary, forms
