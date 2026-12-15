from research.ilm_question_pattern import stratum


def test_matching():
    assert stratum("小李从哪里出发？", "zh") == "where"
    assert stratum("誰是哪個國家的隊長？", "zh") == "multiple"
    assert stratum("她什麼時候作答？", "zh") == "when"
    assert stratum(" In what year did she leave?", "en") == "when"
    assert stratum("Why did she say 'when'?", "en") == "other"
    assert stratum("WHAT CITY is it?", "en") == "where"
    assert stratum("Which way is the airport?", "en") == "other"
    assert stratum(" Whose idea was this?", "en") == "who"
