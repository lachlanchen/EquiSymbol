"""Keep the single local server, input validation, request checks and all earlier tasks."""

from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def client(original, trial=True):
    replacements = {
        'status("result", t(!quick && task !== "read" && !residentWriter ? "openWriter" : "busy"));': 'status("result",t(args.layout==="table"?"gridBusy":!quick && task!=="read" && !residentWriter?"openWriter":"busy"));',
        "function markChoice(trace, out) {": """function markChoice(trace, out) {
             if(trace.path === "table")out.append(tag("div", t("gridLocal"), "originTag"));""",
    }
    for key, value in replacements.items():
        if original.count(key.encode()) != 1:
            raise ValueError("Update the table client for this studio")
        original = original.replace(key.encode(), value.encode())
    add = (ROOT / "table.js").read_bytes()
    if add.count(b"TABLE_TRIAL") != 1:
        raise ValueError("Missing deployment status")
    return (
        original
        + b"\n;\n"
        + add.replace(b"TABLE_TRIAL", b"true" if trial else b"false")
    )


@contextmanager
def serve(engine, port=0, trial=True):
    from equisymbol.field_studio import interface
    from equisymbol.studio_ink import server

    with interface.serve(engine, port) as http:

        class View(http.RequestHandlerClass):
            def send(self, typ, raw):
                if typ.startswith("text/javascript"):
                    old = interface.client(raw, engine.enabled, engine.paragraph_panel)
                    return server.Interface.send(self, typ, client(old, trial))
                if typ.startswith("text/css"):
                    raw += b"\n" + (ROOT / "table.css").read_bytes()
                return super().send(typ, raw)

        http.RequestHandlerClass = View
        yield http
