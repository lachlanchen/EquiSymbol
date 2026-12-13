import pytest
from radial.stream_shelf import Page
from radial.stream_folio import Folio, Glyph
from research.stream_questions import Fact
from research import grade_stream_joint_replies as scorer
from research.stream_foreign_material import lexicons


def test_physical_quotation():
    section = dict(head="彭", source="glyph-origin", facts={"glyph origin": "Drum"}, abridged=[])
    target = Page("彭", (section,), (), "group")
    fact = Fact("glyph origin", "Drum", 1, "glyph-origin", "About")
    spec = dict(
        pronunciation="péng",
        images=["photo", "bronze", "seal"],
        order=[0, 1],
        record="article",
        head="彭",
    )
    title = dict(record="article", key="彭")
    observed = dict(images=["photo", "bronze"], raw="彭 péng. Drum [1]", valid=True, stop="eos")

    def mark(layout="intact", backwards=0, **diff):
        return scorer.check_answer(
            "small", (spec, target, fact), layout, dict(reverse=backwards), title, observed | diff
        )

    assert mark()["strict"] and mark()["full_statement"] and mark()["formation"]
    assert mark("reverse")["strict"]
    assert mark("substitute", images=["bronze", "seal"])["strict"]
    assert mark("substitute", 1, images=["seal", "bronze"])["strict"]
    assert not mark(backwards=1)["main"]
    assert not mark(stop="cap")["main"]
    assert not mark(raw="彭 péng. Drum [3]")["full_statement"]
    assert mark(raw="彭 péng. Drum [3]")["main"]
    title["record"] = "unrelated"
    assert not mark()["main"] and not mark()["strict"]


def test_paired_deployment():
    rows = []
    for method in ("native", "small"):
        for j in range(512):
            # The forward answer alone is always right. Every native reverse is lost.
            yes = method == "small" or j % 2 == 0
            y = {v: yes for v in scorer.FIELDS}
            rows.append(
                dict(
                    index=j // 4,
                    example=j,
                    reverse=j % 2,
                    language=j // 2 % 2,
                    arm=method,
                    rows={x: y for x in scorer.LAYOUTS},
                    all_views=yes,
                    field="analysis",
                )
            )
    results, delta = scorer.summaries(rows)
    assert delta["zh"]["main"]["low"] == 1.0
    assert results["small"]["en"]["paired"]["main"] == 128
    assert results["native"]["zh"]["singles"]["intact"]["main"] == 128
    assert results["native"]["all_four"]["main"] == 0


def test_visible_path():
    chip = Glyph(1, 2, bytes(range(8)))
    bank = Folio((chip,))
    for i, joint in enumerate(lexicons()):
        stop = scorer.END if i == 0 else min(scorer.STOPS)
        a = joint.alphabet.encode("D")[0]
        seq = [(joint.alphabet.action(a), "word"), (bank, "picture"), (Folio(()), "stop")]
        trace = []
        for v, end in seq:
            z = [
                dict(label=u, best_path=u, logp=-0.125, edited=False, choices=2)
                for u in [g.digest for g in v.cells] + [end]
            ]
            trace.append(
                dict(marks=len(v), visual=v.fingerprint, branches=z, logp=-0.125 * len(z), end=end)
            )
        row = dict(actions=[a, joint.start, stop], path=trace)
        stream = Folio(tuple(g for piece, _ in seq for g in piece.cells))
        scorer.verify_path(row, stream, bank, joint, i == 0)
        row["actions"][1] += 1
        with pytest.raises(AssertionError):
            scorer.verify_path(row, stream, bank, joint, i == 0)
