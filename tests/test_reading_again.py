from itertools import product


def test_different_reachable_positions():
    # Distinct answer functions on two questions. Each decision here
    # identifies either one position or an empty selection.
    policies = (((), ()), ((0,), (0,)), ((0,), (1,)))
    alphabet = "abc"
    question = range(2)
    for inspect, expected in [(False, 13), (True, 81)]:
        all_states = {}
        for p, table in enumerate(policies):
            for raw in product(alphabet, repeat=3):
                exposed = [tuple(range(3)) if inspect else table[q] for q in question]
                reply = tuple(
                    (table[q], tuple(raw[i] for i in exposed[q])) for q in question
                )
                key = (p, tuple(raw[i] for i in sorted(set().union(*exposed))))
                assert all_states.setdefault(key, reply) == reply
        assert len(set(all_states.values())) == len(all_states) == expected
