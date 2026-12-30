from research.reading_switch import study as s
from research.observed_pages import study as op
import pytest


def test_archived_input_provenance(monkeypatch):
    # No predictions or held text required.
    record = s.observed_source()
    assert len(op.cases(record)) == 160
    for key in ("ilm_client.py", "equisymbol/document_eye/pages.py"):
        fake = {**record, "bindings": {**record["bindings"], key: "0" * 64}}
        monkeypatch.setattr(s.c, "read", lambda *_: fake)
        with pytest.raises(ValueError):
            s.observed_source()
