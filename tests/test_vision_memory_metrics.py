import torch

from research.vision_memory.evaluate import METHODS, decision, direct


def test_qualified_only_when_stable_and_exact():
    records = {k: dict(n=1260, identical=1260, same_map=1260) for k in METHODS[1:]}
    timing = {
        p: dict(
            summary={
                k: dict(seconds=v, match=True)
                for k, v in zip(METHODS, [20, 18, 16], strict=True)
            }
        )
        for p in ("mixed", "typed")
    }
    check = dict(summary=records)
    assert decision(check, timing)["selected"] == "separate"
    records["separate"]["same_map"] = 1259
    assert decision(check, timing)["selected"] == "together"
    timing["typed"]["summary"]["together"]["match"] = False
    assert decision(check, timing)["selected"] == "prepared"
    timing["typed"]["summary"]["together"]["match"] = True
    timing["mixed"]["summary"]["together"]["seconds"] = 20
    assert decision(check, timing)["selected"] == "prepared"


def test_count_intermediate_visual_differences():
    top = (torch.tensor([[1.0], [1.0]]), torch.tensor([[2.0]]))
    early = [torch.tensor([[2.0], [1.0], [1.0]])]
    r = direct((top, early), (top, [early[0] + 0.5]))
    assert [i["changed"] for i in r] == [0, 0, 3]
    assert r[-1]["max_abs"] == 0.5
