from research.visual_localization import population as p
import itertools


def test_inside_punctuation_and_aliases():
    responses = p.targets(["(ＴＷＯ)", " 12.5% ", "--", "St. John"])
    assert p.targets(["-.5%", ".5", "-5", "5%"]) == {"-.5%", ".5", "-5", "5%"}
    assert responses == {"two", "12.5%", "st.john"}
    candidates = p.spans(["two", "12.5%", "125%", "St.", "John", "two,"], responses)
    assert p.candidates(candidates, responses) == [(0, 1), (1, 2), (3, 5), (5, 6)]
    assert len(p.spans(["two", "", "two"], {"twotwo"})) == 0


def test_exhaust_all_projected_ranges():
    for positions in itertools.permutations(range(5)):
        spans = [(a, b) for a in range(5) for b in range(a + 1, 6)]
        expected = []
        for a, b in spans:
            just = positions[a:b]
            if just == tuple(range(just[0], just[0] + len(just))):
                expected.append((just[0], just[0] + len(just)))
        assert sorted(expected) == p.project(spans, dict(enumerate(positions)))
    assert not p.project([(0, 2)], {0: 7})
    assert p.project([(1, 2)], {1: 0}) == [(0, 1)]
