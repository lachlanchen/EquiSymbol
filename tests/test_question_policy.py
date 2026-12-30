import pytest
import torch
from equisymbol.context_weights import Condition
from equisymbol.question_policy import QuestionPolicy
from research.question_policy import routes, check


def test_choice_depends_on_question_even_when_replacing_page():
    torch.manual_seed(24)
    net = QuestionPolicy().eval()
    q = torch.tensor([[2, 4, 6], [8, 9, 4]])
    page = torch.tensor([[11], [2]])
    a = net(page, q)
    b = net(torch.tensor([[9, 1, 3], [14, 10, 10]]), q)
    assert torch.equal(a, b) and a[0] != a[1]
    assert torch.equal(b, Condition.forward(net, torch.zeros_like(page), q))
    assert all(v is not None for v in torch.autograd.grad(a.sum(), net.parameters()))
    with pytest.raises(ValueError):
        net(page, q[:, :0])


def test_repeated_questions_do_not_carry_after_failure():
    roster = [
        dict(panel="x", i=0, turn=i, index=n, missing=n is None)
        for i, n in enumerate((1, 2, None, 1, 2, 3, 1))
    ]
    sig = {("x", 0): [3, 1, 0, -2, 2, 1, 1], ("x", 1): [2, -5]}
    trace = routes.follow(roster, sig, None)
    assert [v["motion"] if v else None for v in trace] == [
        True,
        True,
        None,
        False,
        False,
        True,
        True,
    ]
    assert not trace[1]["entered"] and trace[-1]["entered"]
    other = routes.follow(roster, sig, {("x", 0): ("x", 1)})
    assert [v["motion"] if v else None for v in other] == [
        True,
        False,
        None,
        False,
        False,
        False,
        False,
    ]
    sample = dict(motion=1.0, neutral=0.25, joint=0.5)
    assert check.score(sample, False, trace[0]) == (0.25, True)
    assert check.score(sample, True, trace[1]) == (1.0, True)
    assert check.score(sample, False, trace[3]) == (0.5, False)
