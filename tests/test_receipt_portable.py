"""The photograph mode must work without access to a workstation page model."""

from hashlib import sha256
import json
import threading

import pytest
from PIL import Image

from radial.stream_folio import png
from equisymbol import receipt
from equisymbol.document_eye import room, till
from equisymbol.visual_dialogue import receipts
import numpy as np
import ilm_client


@pytest.fixture()
def eye():
    class Detector:
        condition = "outside"
        pins = till.api.PAST
        printer = receipts.Printer()

        def __call__(self, raw):
            image, kind = till.plane(raw)
            v = np.zeros(125 + 24 * 44, np.float32)
            v[2 * 25 + 3] = 1.0
            v[125:].reshape(24, 44)[2, :9] = [0.1, 0.2, 0.9, 0.5, 9, 12, 4, 0, 4]
            return till.pack(self, image, kind, self.printer.form(image, v, False), {})

    return receipt.Reader(Detector())


def test_batch_skips_invalid_images_and_preserves_currency_strings(tmp_path, eye):
    raw = png(Image.new("RGB", (518, 303), "white"))
    valid = tmp_path / "台北.png"
    valid.write_bytes(raw)
    out = tmp_path / "readings"
    bad = tmp_path / "bad.webp"
    bad.write_bytes(b"junk")
    other = tmp_path / "unrelated.txt"
    other.write_text("no")
    assert eye.batch([bad, valid, other, tmp_path / "lost", valid], out) == 3
    r = [json.loads(line) for line in (out / "review.jsonl").read_text().splitlines()]
    assert [x["ordinal"] for x in r] == [1, 2, 3, 4, 5]
    assert {x["ordinal"] for x in r if x["state"] == "review"} == {2, 5}
    assert r[1]["input"] == valid.name and r[1]["sha256"] == sha256(raw).hexdigest()
    assert r[1]["values"] == r[4]["values"] == eye(valid).record["values"]
    assert isinstance(r[1]["values"]["total"], str)
    assert r[1]["values"]["cash"] is None
    for i in [1, 4]:
        p = out / r[i]["folder"]
        assert (
            sha256((p / "record.json").read_bytes()).hexdigest()
            == r[i]["record_sha256"]
        )
        assert (p / "total-source.png").is_file() and (p / "answer.eqg").is_file()
    with pytest.raises(FileExistsError):
        eye.batch([], out)


def test_receipt_only_mode_does_not_offer_private_models(eye):
    with room.Application(receipt.workspace(eye.engine), 0) as app:
        thread = threading.Thread(target=app.serve_forever)
        thread.start()
        try:
            c = ilm_client.Reader(port=app.server_port)
            info = c.capabilities()
            assert info["receipt"] and info["about"]["modes"] == ["receipt"]
            assert not (info["books"] or info["spread"] or info["quote"])
            raw = png(Image.new("RGB", (420, 170), "white"))
            assert c.receipt(raw).record["sha256"] == eye(raw).record["sha256"]
            with pytest.raises(ilm_client.ReadingError):
                c.ask("what", mode="extract", document=raw)
        finally:
            app.shutdown()
            thread.join()


def test_wrong_mode_options_before_loading():
    for argv in [
        ["--check", "anything.png"],
        ["--out", "file"],
        ["--port", "0"],
        ["--port", "1234", "wrong.png"],
    ]:
        with pytest.raises(SystemExit):
            receipt.main(argv)
