import torch
from torch import nn

from radial.vision_bridge import DetachedInkHead
from radial.long_vision import ResidualProjection


def test_painting_cannot_change_the_language_gradient():
    torch.manual_seed(13)
    original = nn.Linear(8, 31).requires_grad_(False)
    bridge = ResidualProjection(nn.Linear(8, 8).requires_grad_(False), rank=2)
    head = DetachedInkHead(original, nn.Linear(8, 512))
    inputs = torch.randn(1, 2, 8)
    assert torch.equal(bridge(inputs), bridge.original(inputs))
    logits = head(bridge(inputs))
    head.last_ink.sum().backward()
    assert bridge.up.weight.grad is None and head.motor.weight.grad is not None
    logits.sum().backward()
    assert torch.count_nonzero(bridge.up.weight.grad)
    with torch.no_grad():
        head.motor.weight.fill_(100)
        head.capture = True
        assert torch.equal(head(bridge(inputs)), original(bridge(inputs)))
    assert head.frames[-1].shape == (16, 32)
