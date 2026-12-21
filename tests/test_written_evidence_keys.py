from research.written_evidence import score as s


def test_join_keys_and_two_text_rules():
    assert s.scan_key({"key": 102}) == s.c.digest("102")
    pair = [
        dict(id=k, record=dict(text=t, valid=True, stop="stop"))
        for k, t in [("date", "1 / 08"), ("total", "MYR 1,234.00")]
    ]
    src = dict(entities=dict(date="1/08", total="1234.00"))
    assert s.receipt_text(pair, src) == ([False, False], [True, True])
    pair[1]["record"]["stop"] = "cap"
    assert s.receipt_text(pair, src) == ([False, False], [True, False])
    assert s.receipt_text(pair, {}) == ([False, False], [False, False])
