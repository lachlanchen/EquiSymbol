import json
from base64 import b64decode

import pytest

from tools.offline_reader import PAYLOAD, sha, assemble


@pytest.fixture
def files(tmp_path):
    doc = b"<html>" + PAYLOAD + b"</script></html>"
    content = bytes(range(256)) * 3000 + b"z"
    model = tmp_path / ("read-" + sha(content)[:16] + ".eqm")
    model.write_bytes(content)
    (tmp_path / "read.html").write_bytes(doc)
    spec = dict(sha=sha(content), size=len(content), file=model.name)
    site = json.dumps(
        dict(eligible=True, spec=spec, files={"read.html": sha(doc)})
    ).encode()
    (tmp_path / "site.json").write_bytes(site)
    (tmp_path / "browser.json").write_text(
        json.dumps(dict(passes=True, model=sha(content), site=sha(site)))
    )
    return tmp_path / "result.html", model


def install(target):
    return assemble(target, folder=target.parent, receipts=target.parent)


def test_round_trip(files):
    target, model = files
    data = install(target).read_bytes().split(PAYLOAD)[1].split(b"</script>")[0]
    assert b64decode(data, validate=True) == model.read_bytes()
    with pytest.raises(FileExistsError):
        install(target)


@pytest.mark.parametrize("failure", ["model", "app", "browser", "site"])
def test_reject(files, failure):
    target, model = files
    if failure == "app":
        (target.parent / "read.html").write_text("incomplete")
    elif failure == "model":
        model.write_bytes(model.read_bytes()[1:])
    elif failure == "site":
        path = target.parent / "site.json"
        path.write_bytes(path.read_bytes() + b" ")
    else:
        path = target.parent / "browser.json"
        path.write_text(path.read_text().replace("true", "false"))
    with pytest.raises(ValueError):
        install(target)
    assert not target.exists()
