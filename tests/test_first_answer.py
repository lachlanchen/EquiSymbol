import pytest

from research.page_flow.compare import assess, ORDER, reserve


def make():
    views = reserve.VIEWS
    controls = dict(
        decision=dict(
            total=100,
            weight_ratio=100,
            views={
                v: dict(
                    image_gain=True, physical_floor=-0.01, spelling_floor=-0.02, combined_floor=-0.024
                )
                for v in views
            },
        ),
        timing={"qwen-" + v: dict(full=dict(median_seconds=26.0, median_ms=200)) for v in views},
    )
    calls = [
        dict(
            view=views[(i % 4) // 2],
            changed=[],
            score_error=0.0,
            identical=True,
            failed=False,
            score_equal=True,
        )
        for i in range(4096)
    ]
    times = [
        dict(
            method=arm,
            sweep=s,
            view=v,
            ns=(2_000_000 if arm == "streamed" else 1_000_000),
            identical=True,
            score_equal=True,
            same_as_full=True,
        )
        for v in views
        for arm in ORDER
        for s in range(3)
        for j in range(128)
    ]
    return calls, times, controls


def test_fair():
    calls, times, controls = make()
    result, stats, d = assess(calls, times, controls, True)
    assert result["scans"] == 1024 and result["identical"] == 4096
    assert d["matched_100x"] and d["deploy"]
    assert stats["clean"]["ratio"] == 2
    controls["decision"]["views"]["jpeg"]["spelling_floor"] = -0.04
    d = assess(calls, times, controls, True)[-1]
    assert d["ratio_100"] and d["deploy"] and not d["matched_100x"]


@pytest.mark.parametrize("violation", ["erased", "timing", "device", "speed", "controls"])
def test_veto(violation):
    calls, times, controls = make()
    if violation == "erased":
        calls[4003].update(identical=False, changed=["scan"])
    elif violation == "timing":
        times[-1]["same_as_full"] = False
    elif violation == "speed":
        for r in times:
            if r["method"] == "flow" and r["view"] == "jpeg":
                r["ns"] *= 3
    elif violation == "controls":
        controls["decision"]["views"]["clean"]["image_gain"] = False
    d = assess(calls, times, controls, violation != "device")[-1]
    assert not d["matched_100x"]
    assert d["deploy"] == (violation == "controls")
