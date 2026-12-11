import numpy as np

from radial import vision_paired_reader as reading


def test_both_evidence_decisions_share_one_image_prefill(monkeypatch):
    class Receiver:
        weights = {key:key for key in ("parent","specialist","reading")}
        bundle = "test"
        coefficients = np.array([1.0,0.0])
        reader_coef = np.array([0.0,1.0])
        threshold = reader_threshold = .5
        bias = reader_bias = 0.
        def select(self, name):
            self.active = name
        def encode(self, turns, images):
            return images[0]

    seen = []
    def feature(chat, inputs):
        assert chat.active == "specialist"
        seen.append(1)
        return np.array(inputs)
    monkeypatch.setattr(reading,"state_feature",feature)
    chat=Receiver()
    for image,expected in (([1.,1.],"specialist"),([0.,1.],"reading"),([0.,0.],"parent")):
        result=reading.PairedReader.route(chat,[],[image])
        assert result["selected"]==result["adapter"]==chat.active==expected
    assert reading.PairedReader.route(chat,[],[])["selected"]=="parent"
    assert len(seen)==3
