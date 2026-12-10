import torch
from radial.tenfold import TenfoldLM
from research.story.data import SIZE

def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    x=torch.randint(SIZE,(2,5))
    y=torch.randint(SIZE,(2,5))
    for arm in ("tenfold","tenfold-flat"):
        net=TenfoldLM(torch.randperm(SIZE),arm)
        n=sum(p.numel() for p in net.parameters())
        assert n<=1054307
        loss=net.losses(x,y)
        for j in range(5):
            probs=net.next_logp(x[:,:j+1])
            torch.testing.assert_close(probs.exp().sum(-1),torch.ones(2))
            torch.testing.assert_close(loss[:,j],-probs[range(2),y[:,j]],atol=.00002,rtol=.00002)
        loss.mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        for p in net.parameters():p.data.zero_()
        torch.testing.assert_close(net.next_logp(x).exp(),torch.full((2,SIZE),1/SIZE))
        print(arm,n)

if __name__=="__main__": main()
