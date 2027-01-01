from copy import deepcopy
import pytest

from research.museum_screens.reserve import check_pair
from research.museum_screens.grade import summarize, ALL
from research.museum_screens.study import LANGS


def test_answer_positions_and_identity():
    def q(side, query, answer):
        return dict(id="r-tc", side=side, question=query, answers=[answer])

    pair = [q(0, "何年？", "1900"), q(1, "何地？", "天津")]
    source = "1900年，天津"
    assert check_pair(pair[::-1], "r-tc", source) == pair
    with pytest.raises(AssertionError):
        check_pair(pair, "r-tc", "1900年，北京")
    with pytest.raises(AssertionError):
        check_pair([pair[0], q(1, "何地？", "１９００")], "r-tc", source + "１９００")


def test_pairs_qualify_only_with_reuse_and_matched_questions():
    rows = []
    sources = {}
    for lang in LANGS:
        for n in range(8):
            key = f"p{n}-{lang}"
            sources[key] = dict(chars=7, compact_chars=7, compact_edits=0, edits=0)
            for side in (0, 1):
                for arm in ALL:
                    ok = int(arm == "screen" and n < 4)
                    rows.append(
                        dict(
                            id=key,
                            side=side,
                            lang=lang,
                            arm=arm,
                            wall=1.0,
                            f1=float(ok),
                            exact=ok,
                            emitted=True,
                            repeat=True,
                        )
                    )
    data, together = summarize(rows, sources)
    assert together["screen"] == {"3": 8, "0": 8, "1": 0, "2": 0}
    assert all(r["qualified"] for r in data.values())
    broken = deepcopy(rows)
    broken[0]["repeat"] = False
    assert not summarize(broken, sources)[0]["en"]["qualified"]
    for row in rows:
        if row["arm"] == "screen":
            row["exact"] = int(row["side"] == 0)
    assert not any(v["qualified"] for v in summarize(rows, sources)[0].values())
