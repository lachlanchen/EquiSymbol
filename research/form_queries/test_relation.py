import torch
from equisymbol import form_queries as q


def test_pooled_routes():
    # Two individually weaker routes return the same value.
    sim = torch.tensor([[[0.43, 0.31, 0.26, 0.0, 0.0]]]).log()
    pair = torch.full((1, 5, 5), -torch.inf)
    pair[0, torch.arange(5), [3, 4, 4, 0, 0]] = 0
    first, second, last = q.address(sim, torch.zeros(1, 5), pair)
    assert first.argmax() == 0 and second[0, 0].argmax() == 3 and last.argmax() == 4
    torch.testing.assert_close(last[0, 0, 4].exp(), torch.tensor(0.57))


def test_layout_and_symmetry():
    torch.manual_seed(6722)
    net = q.Reader().eval()
    assert net.inventory() == dict(detector=688297, words=631137, links=178435, total=1497869)
    a = torch.rand(2, 1, 128, 128)
    with torch.inference_mode():
        boxes = q.locate(net.detector(a), 24)
        v = net.words(q.crop(a, boxes.boxes)).reshape(2, 24, -1)
        k, links, _, _ = net.links(boxes, v)
        s = v[:, :7] @ v.transpose(1, 2)
        x, y, p = q.address(s, k, links)
        torch.testing.assert_close(p.exp(), x.exp() @ y.exp())
        torch.testing.assert_close(p.exp().sum(-1), torch.ones(2, 7))
        assert not y.exp().diagonal(dim1=1, dim2=2).any()
        order = torch.randperm(v.shape[1])
        b = q.Regions(boxes.boxes[:, order], boxes.score[:, order], boxes.roles[:, order])
        k2, l2, _, _ = net.links(b, v[:, order])
        x2, y2, p2 = q.address(s[:, :, order], k2, l2)
        torch.testing.assert_close(x2, x[:, :, order])
        torch.testing.assert_close(y2, y[:, order][:, :, order])
        torch.testing.assert_close(p2, p[:, :, order])


def test_edge_coordinates_and_ink():
    x = torch.arange(100).view(1, 1, 10, 10).float()
    r = torch.tensor([[[0.0, 0.0, 3.0, 2.0], [6.0, 7.0, 9.0, 9.0]]])
    y = q.crop(x, r, height=2, width=3)
    torch.testing.assert_close(y[0, 0], x[0, 0, :2, :3])
    torch.testing.assert_close(y[1, 0], x[0, 0, 7:9, 6:9])


def test_right_control():
    loc = torch.tensor(
        [[[5, 10, 8, 20], [9, 8, 18, 12], [3, 11, 5, 15], [8, 16, 10, 20]]], dtype=torch.float32
    )
    info = q.Regions(loc, torch.ones(1, 4), torch.eye(4)[torch.tensor([[0, 1, 1, 0]])])
    assert q.closest(info, torch.tensor([[0]])).item() == 1
    info.roles.zero_()
    assert q.closest(info, torch.tensor([[0]])).item() == 3
