from research.visual_library import grade, ledger


def faux():
    qs = []
    cases = []
    for lang in (0, 1):
        for j in (0, 1):
            marks = ["b", "a", "read"] if j else ["a", "b", "read"]
            qs.append(
                dict(
                    zh=lang,
                    variant=j,
                    fields=["oracle", "bronze", "Mandarin"],
                    marks=marks,
                )
            )
            cases.append(
                dict(
                    title=dict(record=dict(text="Study", valid=True, stop="close")),
                    status="opened",
                    views={
                        k: dict(
                            input=dict(rgb="clear"),
                            answer=dict(marks=marks, stop="stop"),
                        )
                        for k in ledger.VIEWS
                    },
                )
            )
    key = dict(
        rank="a",
        pool="sign",
        kind="sign",
        family="fam",
        catalogue="study",
        questions=qs,
        title="Study",
        images=dict(clear="clear"),
    )
    return key, cases


def test_correct_page_and_termination_are_both_required():
    key, cases = faux()
    assert grade.totals([grade.results(key, cases)])["actual"]["paired"] == 2
    cases[0]["title"]["record"]["text"] = "Other"
    cases[2]["views"]["actual"]["answer"]["stop"] = "cap"
    data = grade.totals([grade.results(key, cases)])
    assert data["actual"]["success"] == 2 and data["actual"]["paired"] == 0
    assert data["clear"]["paired"] == 2 and data["actual"]["ink_only"] == 4
    assert data["actual"]["historical"] == 8 and data["actual"]["drawings"] == 6
    cases[1]["views"]["actual"] = None
    cases[1]["status"] = "title_absent"
    cases[1]["title"]["record"]["text"] = "unknown"
    data = grade.totals([grade.results(key, cases)])
    assert data["actual"]["success"] == 1 and data["actual"]["stop"]["absent"] == 1


def test_same_case_cannot_gain_credit_for_both_orders():
    key, cases = faux()
    for c in cases:
        for v in ("actual", "blind"):
            c["views"][v]["answer"]["marks"] = ["b", "a", "read"]
    bad = grade.results(key, cases)
    data = grade.totals([bad])
    assert data["actual"]["success"] == 2 and data["actual"]["paired"] == 0
    assert data["actual"]["reversed"] == 2 and data["actual"]["changed"] == 0
    key, cases = faux()
    for c in cases[:2]:
        c["views"]["blind"]["answer"]["marks"] = []
    good = grade.results(key, cases)
    report = grade.pool(dict(adapted=[good] * 64, untouched=[bad] * 64))
    assert report["gain"] and report["binding"]
    assert report["gaps"]["labels"]["lower"] == 0.5
    assert report["gaps"]["actual"]["gains"] == 128
    assert report["gaps"]["actual"]["lower"] == 1
    same = grade.pool(dict(adapted=[bad] * 64, untouched=[bad] * 64))
    assert not same["gain"]
    assert not grade.pool(dict(adapted=[good] * 63, untouched=[bad] * 63))["binding"]
