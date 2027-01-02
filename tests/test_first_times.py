from research.first_pass.measure import compare, ORDER


def timings():
    return [
        dict(
            mode=kind,
            saved_s=20 if kind == "stock" else 15,
            setup_s=10,
            process_s=23,
            cpu_s=14,
            rss_kib=20,
            allocated=7,
            question_s=1,
            equal=1,
            rows=1,
        )
        for p in ORDER
        for kind in p
    ]


def test_every_pair():
    a = timings()
    assert compare(a)["ratio"] == 0.75 and all(compare(a)["criteria"].values())
    a[1]["saved_s"] = 20
    assert compare(a)["criteria"] == dict(median=True, paired=False, replies=True)
    a[2]["equal"] = 0
    assert not compare(a)["criteria"]["replies"]


def test_primary_is_time_until_saved():
    a = timings()
    for k in a:
        if k["mode"] == "first":
            k["saved_s"] = 19
            k["process_s"] = 1
    assert not compare(a)["criteria"]["median"]
