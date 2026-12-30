"""Preserve both study addresses when joining the old paragraph inputs."""


def test_original_layout_plan_and_original_print_plan(monkeypatch):
    from research.one_field import paragraphs as p

    data = {
        "bindings": {
            "plan": "source-id",
            "methods": {
                p.printing.selection.NOMINEE: {
                    "reader": p.c.ORDER[0],
                    "archive": "paired-id",
                }
            },
        }
    }
    monkeypatch.setattr(
        p.release, "verified", lambda _: {"bindings": {"study": "paired-id"}}
    )
    monkeypatch.setattr(p.printing, "closed", lambda _: data)
    b = p.binding("current-id", "earlier-id")
    assert b["plan"] == p.c.RULE
    assert b["printing_plan"] == "source-id"
    assert b["earlier"] == "earlier-id" and b["model"] == "current-id"
    assert b["nominee"] == p.c.ORDER[0]
