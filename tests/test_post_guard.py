"""The viewer's one kind of write: an add-on's own form (the chat's model
form saves chat.conf, key and all). Core guards every POST before an add-on
sees it: only the page's own origin, only JSON, only an add-on's path."""

from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from gmpas import viewer


@pytest.fixture
def conf(tmp_path, monkeypatch):
    path = tmp_path / "chat.conf"
    monkeypatch.setenv("GMPAS_CHAT_CONFIG", str(path))
    return path


@pytest.fixture
def server(conf):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), viewer._handler(None, "<p>page</p>"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def _post(port, body, path="/api/chat/config", **headers):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    data = json.dumps(body).encode()
    con.request("POST", path, body=data,
                headers={"Content-Length": str(len(data)), **headers})
    status = con.getresponse().status
    con.close()
    return status


FORM = {"url": "http://127.0.0.1:11434", "model": "m"}


@pytest.mark.parametrize("origin, ctype", [
    (None, "application/json"),                    # no Origin: not a page's form
    ("http://evil.example", "application/json"),
    ("http://127.0.0.1:1", "application/json"),     # another page on this machine
    ("null", "application/json"),
    ("SELF", "text/plain"),                        # a form post needs no preflight
])
def test_anything_but_the_page_s_own_json_is_refused(server, conf, origin, ctype):
    headers = {"Content-Type": ctype}
    if origin:
        headers["Origin"] = f"http://127.0.0.1:{server}" if origin == "SELF" else origin
    assert _post(server, FORM, **headers) == 403
    assert not conf.exists()


def test_a_post_to_anything_but_an_add_on_s_form_is_not_found(server):
    assert _post(server, FORM, path="/api/frame", Origin=f"http://127.0.0.1:{server}",
                 **{"Content-Type": "application/json"}) == 404
