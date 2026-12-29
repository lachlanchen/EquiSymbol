from research.turn_memory.lessons import pieces, alignment, norm, labels
from collections import defaultdict


def spelled(text, reply, lo=-1, hi=-1, bank=None):
    words = list(pieces(text))
    by = defaultdict(list)
    for j, k in enumerate(words):
        by[k.key].append(j)
    return alignment(text, words, by, reply, (lo, hi), bank or {})


def test_rationale_restricts_repeated_spans_and_releases_without_addresses():
    p = "The girl moved the stone. The girl ran home."
    bank = {"girl": 4}
    assert spelled(p, "a girl", 27, 39, bank) == ([(30, 34)], 4, 1.0)
    assert spelled(p, "the GIRL", bank=bank) == ([(4, 8), (30, 34)], 4, 1.0)
    assert spelled(p, "boy", bank={"boy": 2}) == ([], 2, 1.0)


def test_literal_only_conservative_alignment():
    p = "At 3:30 PM he left. He went up the hill!"
    assert spelled(p, "330 pm") == ([(3, 10)], -1, 1.0)
    assert spelled(p, "left house", 0, 19) == ([(14, 18)], -1, 0.5)
    assert spelled(p, "left he went climbing", 20, 40) == ([(20, 27)], -1, 0.5)
    assert spelled(p, "house", 0, 19) == ([], -1, 0.0)
    assert spelled(p, "up hill") == ([(28, 39)], -1, 1.0)
    assert spelled(p, "the") == ([], -1, 0.0)
    assert norm("It's a story.") == "its story"


def test_combined_stream_resets_between_stories():
    rows = [
        dict(
            story="Go back",
            id=x,
            questions=[dict(input_text=q) for q in ["Go?", "Who?"]],
            answers=[
                dict(span_start=0, span_end=7, span_text="Go back", input_text="go")
                for _ in range(2)
            ],
        )
        for x in "12"
    ]
    records, context, data, stats = labels(rows, ["go"])
    assert context == ["Go?", "Go? Who?"] * 2
    assert data.tolist() == [[0, 0, 7, 0, 2], [1, 0, 7, 0, 2]] * 2
    assert stats["counts"]["both"] == 4 and len(records) == 4
