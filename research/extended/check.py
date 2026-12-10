"""Compare the trained-route loss and the exhaustive normalized output."""
import torch
from radial.story_common import CommonExitLM, SIZE


def check():
    torch.manual_seed(1)
    torch.set_num_threads(1)
    model = CommonExitLM(torch.randperm(SIZE)).eval()
    x = torch.randint(SIZE,(2,5))
    y = torch.randint(SIZE,(2,5))
    losses = model.losses(x,y)
    for j in range(x.shape[1]):
        p = model.next_logp(x[:,:j+1])
        torch.testing.assert_close(p.exp().sum(1),torch.ones(2))
        torch.testing.assert_close(-p[torch.arange(2),y[:,j]],losses[:,j],rtol=2e-5,atol=2e-5)
    losses.mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    for p in model.parameters():
        p.data.zero_()
    torch.testing.assert_close(model.next_logp(x).exp(),torch.full((2,SIZE),1/SIZE))
    print("Route probabilities, neutral law and gradients passed")


if __name__=="__main__":
    check()
