"""The projected measurements should never replace the ink or the copy origin."""

import json

import pytest
import torch
from radial.ilm import calibrated as k, address
from radial.ilm.tokens import Pieces, vocabulary


@pytest.fixture(scope="module")
def reader():
    torch.set_num_threads(1)
    return k.Reader.bundled()


def test_round_trip(reader):
    base = reader.keys.stream("silver")
    sequence = Pieces.native(vocabulary().encode("silver"))
    assert reader.keys.stream(sequence).visual == base.visual
    page = reader.page("silver lies near a river")
    ref = address.Reader(reader.model).page(page.tape).ask(base)
    for key in (base, base.blind(), sequence, base.visual):
        out = page.read([key])
        assert out.measured == out.projected
        assert out.replies[0] == ref
    reco = page.read([base, sequence, base.visual, base.blind(), "silver"], together=True)
    assert reco.matching.unique and len(reco.matching.fixed) == 6
    for x in reco.replies:
        assert x.request == base.visual.fingerprint
        assert x.first.verify(page.tape) and x.second.verify(page.tape)


def test_cli(tmp_path, reader):
    support = reader.keys.stream("abcdefghijklmnopqrstuvwxyz").visual
    img = tmp_path / "request.png"
    img.write_bytes(reader.keys.stream("salt").visual.framed())
    frame = tmp_path / "frame.png"
    frame.write_bytes(support.framed())
    args = k.parser().parse_args(
        [
            "--question-frame",
            str(img),
            "--support-frame",
            str(frame),
            "--together",
            "--source",
            "salt and pepper",
            "--output",
            str(tmp_path / "new"),
        ]
    )
    result = k.execute(args)
    assert result["collection"]["distinct"] == 26
    assert result["projected"] == result["measured"]
    assert json.loads((args.output / "reply.json").read_text()) == json.loads(json.dumps(result))
    with pytest.raises(ValueError):
        k.execute(args)


def test_reject(reader):
    p = reader.page("east of here")
    with pytest.raises(ValueError):
        p.read(["o"], support=["abc"])
    with pytest.raises(ValueError):
        p.read([], together=True)
    with pytest.raises(ValueError):
        k.Reader.bundled(mode="random")
    with pytest.raises(ValueError):
        k.Reader.bundled(mode="raw").page("abc").read(["a"], together=True)
