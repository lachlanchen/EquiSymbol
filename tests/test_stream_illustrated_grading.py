"""Structural checks on synthetic answers only. No reserved source access."""

from dataclasses import replace
from types import SimpleNamespace
import pytest
from radial.stream_codec import END, V
from radial.stream_folio import Folio, Glyph
from radial.stream_local_words import Realization
from research.grade_stream_illustrated import painted, earned, sources, citations, decision, ORDER

A = Glyph(1, 1, bytes([3, 41, 22, 254]))
B = Glyph(1, 1, bytes([3, 41, 22, 253]))
HEAD = "甲"
SAY = "甲 jiǎ sample [1]"
LEXICON = [SAY.encode(), "￼".encode(), b"\xf0\x9a", "甲".encode()[:1], "甲".encode()[1:]]
SITE = dict(source="hanziyuan", head=HEAD, facts={"analysis": "sample"}, abridged=[])
PAGE = SimpleNamespace(head=HEAD, sections=[SITE])


def test_projection_is_not_an_address():
    r = Realization(Folio((A, A, B, B, A, A)), (1, V + 1, 2, V, 3, 4), (1, 0), False, "cap", None, {})
    assert painted(r, LEXICON) == [A, A]
    # The literal placeholder has the same pixels as the first true output.
    with pytest.raises(ValueError, match="Unmatched"):
        painted(replace(r, addresses=(1,)), LEXICON)
    with pytest.raises(ValueError, match="Unmatched"):
        painted(replace(r, visual=Folio(r.visual.cells[1:])), LEXICON)


def test_complete_grounded_requires_actual_order_and_end():
    r = Realization(
        Folio((A,) * len(SAY) + (A, B)), (0, V, V + 1, END), (0, 1), True, "eos", SAY + "￼￼", {}
    )

    def check(ans=r, order=(A, B), reading="jiǎ", doc=PAGE):
        return earned(HEAD, doc, ans, PAGE, reading, order, LEXICON)

    assert check()["grounded"] and check()["construction"]
    assert check(order=(B, A))["reversed"] and not check(order=(B, A))["pictures"]
    assert not check(order=(A, A))["pictures"]
    assert not check(doc=None)["grounded"]
    assert not check(reading="jia")["main"]
    assert not check(replace(r, stop="cap", actions=r.actions[:-1]))["main"]
    assert not check(replace(r, raw=SAY + " [g0]"))["main"]


def test_abridged_sibling_and_index_are_not_origins():
    alt = SimpleNamespace(
        head=HEAD, sections=[dict(SITE, abridged=["analysis"]), dict(SITE, head="乙"), SITE]
    )
    assert sources(alt) == [("analysis", 3, "sample")]
    assert not citations(alt, SAY)
    assert citations(alt, "[3] sample") == [("analysis", 3)]
    assert not citations(alt, "[4] sample")
    assert not citations(alt, "subsample [3]")
    assert not citations(alt, "[3] sampled")


def test_hold_choice_even_if_another_arm_qualified():
    def make():
        return dict(
            available=59,
            outcomes={
                a: dict(full=dict(main=33), eligible=dict(grounded=30)) for a in ("ordinary", "pointer")
            },
            comparisons={
                a: dict(main=dict(interval=[0.01, 0.1]), grounded=dict(interval=[0.005, 0.2]))
                for a in ("ordinary-original", "pointer-original", "pointer-ordinary")
            },
        )

    summaries = {k: {v: make() for v in vv} for k, vv in ORDER.items()}
    assert decision("pointer", summaries)["deployment"]
    summaries["change"]["direct"]["outcomes"]["pointer"]["full"]["main"] = 32
    assert not decision("pointer", summaries)["deployment"]
    assert decision("ordinary", summaries)["deployment"]
    summaries["standard"]["drawing"]["comparisons"]["pointer-ordinary"]["main"]["interval"][0] = -0.05
    assert not decision("pointer", summaries)["copy_advantage"]
