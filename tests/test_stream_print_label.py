import pytest
from radial.stream_print_label import decide


def test_no_inventory():
    assert decide(None, "AB", (0.93, 0.91), 0.9) == ("AB", "spelling")
    assert decide("A", "CD", (0.89, 0.93), 0.9) == (None, "unread")
    assert decide("AC", "AB", (0.06, 0.98), 0.9) == (None, "unread")
    assert decide("AC", "AB", (0.92, 0.18), 0.9) == ("AC", "whole")
    assert decide("A", "A", (0.01,), 0.9) == ("A", "agreement")
    assert decide(None, None, (), 0.9) == (None, "unread")
    with pytest.raises(ValueError):
        decide("AC", "A", (), 0.9)
