import numpy as np
from research.vision_free_ink import scores


def test_blank_alias_and_non_nearest():
    bank=np.zeros((4,16,32),dtype=np.uint8)
    bank[1:3,2,4]=255
    bank[3,2,5]=255
    frames=np.stack([bank[2],bank[3],bank[1]])
    a,b,c=scores(bank,frames,[1,1,0])
    assert a["target_among_closest"] and a["closest_ids"]==2
    assert not b["target_among_closest"] and b["min_distance"]==0
    assert not c["visible"] and not c["target_among_closest"]
