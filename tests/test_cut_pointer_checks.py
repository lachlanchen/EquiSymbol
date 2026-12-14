from itertools import product
from rapidfuzz.distance import Levenshtein

from research import grade_stream_cut_pointer as grade, check_stream_cut_pointer as verify


def test_independent_address_spelling():
    alphabet = ["".join(s) for n in range(4) for s in product("木体a", repeat=n)]
    alphabet += ["𡚾ab" * 73, "𡚾c" * 113]
    for a, b in product(alphabet, repeat=2):
        assert verify.edits(a, b) == Levenshtein.distance(a, b)


def test_resample_the_article():
    rows = []
    for lang in ("en", "zh"):
        for family in range(8):
            for e, slot in product(["clean", "noisy"], range(2)):
                methods = {}
                for key in grade.METHODS:
                    covered = key.endswith("cuts") or key.endswith("anchors")
                    if key == "dual":
                        covered = lang == "en"
                    methods[key] = dict(covered=covered, strict=False, returned=True, spelling=False)
                rows.append(
                    dict(
                        family=family,
                        language=lang,
                        edition=e,
                        question=slot,
                        query=5,
                        characters=40,
                        possible=True,
                        strict=False,
                        errors={k: [2, 3] for k in grade.trial.MODES},
                        methods=methods,
                    )
                )
    results, decisions = grade.summarize(rows)
    for verdict in decisions.values():
        assert verdict == dict(
            adaptation=True, dual=True, anchoring=False, eligible_for_live=True, eligible_anchor=False
        )
    assert results["en"]["clean"]["methods"]["native-cuts"]["all"] == 8
    assert results["zh"]["both"]["contrasts"]["partner-cuts_vs_dual"]["lower"] == 1
    assert verify.stats(rows, dict(results=results, decision=decisions))["limits"] == 96
