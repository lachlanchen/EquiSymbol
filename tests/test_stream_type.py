import torch
from research.train_stream_type import Prints,H,W,K,N


def test_data_augmentation_keeps_shape_and_addresses():
    from unittest.mock import patch
    torch.manual_seed(2449)
    obj=Prints.__new__(Prints)
    obj.device="cpu"
    obj.images=torch.zeros((4,1,H,W),dtype=torch.uint8)
    obj.images[:,:,6:26,20:60]=252
    obj.labels=torch.zeros((4,K+2),dtype=torch.long)
    obj.labels[:,:2]=torch.tensor([[90,2],[100,3],[120,5],[320,11]])
    obj.labels[:,2:]=torch.arange(1,K+1)
    def mock_randint(n,shape,device):
        assert n==N
        return torch.arange(shape[0])
    with patch("torch.randint",mock_randint):
        ink,y,n=obj.next(4)
    assert (ink.flatten(1).max(-1).values>.3).all()
    assert (ink.flatten(1).mean(-1)<.25).all()
    assert list(ink.size())==[4,1,H,W]
    assert n.tolist()==[2,3,5,11]
    assert torch.equal(y,obj.labels[:,2:])
