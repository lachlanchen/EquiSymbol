from test_diagram_coupling_emit import example
from research.diagram_coupling import audit, emit
import pytest


def test_verification(monkeypatch, tmp_path):
    reader, rows, data = example(monkeypatch, tmp_path)
    sizes = [(90, 100)] * 3
    monkeypatch.setattr(audit, "shape", lambda *args: (1, 4, 4))
    for arm in ("original", "ink"):
        obj = emit.issue(reader, arm, rows, data, "a")
        obj["stamp"] = "a"
        result = audit.close_one(
            obj, arm, rows, data, sizes, reader.proc.tokenizer, reader.code
        )
        assert result["rows"] == 3 and result["max_logit_error"] < 1e-5
        assert not sum(result["option_changes"].values())
        assert result["observations"] == (36 if arm == "ink" else 6)
        if arm == "ink":
            assert result["times"]["three"]["n"] == 2
            bad = emit.folder(arm) / "decisions.jsonl.gz"
            bad.write_bytes(b"broken")
            with pytest.raises(ValueError):
                audit.close_one(
                    obj, arm, rows, data, sizes, reader.proc.tokenizer, reader.code
                )
