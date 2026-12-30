"""The answer record is indexed into its source, which owns the length."""

from collections import Counter
from types import SimpleNamespace
import pytest
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from equisymbol import article
from equisymbol.visible_reply import Carrier
from research.scientific_reading import seal


def test_use_observed_field_length_and_check_proposed_interval():
    source = article.capture("The lake.")
    q = article.capture("The what?")
    packet = Carrier.make(lexicon(), Folio(source.visual.cells[4:8]))
    doc = SimpleNamespace(sources=[source], index=SimpleNamespace(fields=[6]))
    record = dict(
        seconds=0.22,
        slot=0,
        parent=6,
        error=None,
        probability=0.8,
        bank_mass=0.15,
        kind="quote",
        start=4,
        stop=8,
        original="key",
        display="key",
        boxes=None,
        word=None,
        length=4,
        text="lake",
        unreadable=0,
        symbols=len(packet.addresses),
    )

    def verify(**extra):
        stats = Counter()
        seal.answer(
            record | extra, doc, q, {"key": packet.payload}.__getitem__, [], (), stats
        )
        return stats

    assert verify()["answer_marks"] == 4
    with pytest.raises(AssertionError):
        verify(n=29)
    with pytest.raises(AssertionError):
        verify(start=7, stop=11)
    with pytest.raises(AssertionError):
        verify(start=3, stop=7)
