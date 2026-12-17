"""A browser can work with an isolated localhost model without other services."""

from http.client import HTTPConnection
import json
from threading import Thread
from equisymbol.lightbox import Local
from research.test_visual_workspace import Reader, stream
from equisymbol import visual_workspace as w


def test_page_api():
    workspace = w.Workspace(Reader(), "empty", kind="test")
    with Local(workspace) as app:
        worker = Thread(target=app.serve_forever, kwargs={"poll_interval": 0.03})
        worker.start()

        def send(resource, expected=200, body=None, origin=None):
            conn = HTTPConnection(app.host, timeout=5)
            try:
                conn.request(
                    "GET" if body is None else "POST",
                    resource,
                    headers={"Content-Type": "application/json", "Origin": origin or app.url},
                    body=None if body is None else json.dumps(body),
                )
                res = conn.getresponse()
                assert res.status == expected
                assert res.headers["Cache-Control"] == "no-store"
                data = res.read()
                if res.headers.get_content_type() == "application/json":
                    return json.loads(data)
                return data
            finally:
                conn.close()

        try:
            assert b"Reading room" in send("/?sample=empty")
            assert b"fetch(" in send("/app.js")
            assert b":root" in send("/style.css")
            send("/missing", 404)
            send("/page", 403, dict(op="model"), "null")
            assert not send("/page", body=dict(op="model"))["can_fill"]
            send("/page", 422, dict(op="read"))
            packet = w.encoded(stream().framed())
            page = send("/page", body=dict(op="open", source=dict(frames=[packet])))
            assert page["length"] == 5
            ask = dict(op="read", revision=page["revision"], question=dict(text="?"), pictures_only=True)
            result = send("/page", body=ask)
            assert "spelling" not in result["reply"]
            assert result["reply"]["start"] == 1
            assert "working" not in result
            send("/page", body=dict(op="close", revision=page["revision"]))
            send("/page", 422, ask)
        finally:
            app.shutdown()
            worker.join()
