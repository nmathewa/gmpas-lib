"""What keeps a gmpas server to its owner on a shared machine.

Every user of an HPC login node reaches 127.0.0.1, so `gmpas view` makes an
access token that every request must carry; the printed address has it, and
the first visit trades it for a cookie. Another web site cannot make the
browser act on the viewer, a request cannot make the server hold unbounded
memory or inject headers, an expression is parsed and never evaluated, and
a mesh cache that has been tampered with is built again rather than trusted.
"""

from __future__ import annotations

import http.client
import json
import os
import threading

import numpy as np
import pytest

from conftest import write_mesh

TOKEN = "s3cret-token-for-tests"
FRAME = "/api/frame?var=areaCell&time=0&level=0&extent=0,10,0,5"


@pytest.fixture
def server(tmp_path):
    from gmpas.viewer import PAGE, Viewer, _handler, bind

    run = tmp_path / "run"
    run.mkdir()
    write_mesh(run / "history.2012-01-01_00.00.00.nc", [(0.0, 0.0), (10.0, 0.0)])
    v = Viewer(run, nx=40, ny=30)
    srv = bind(_handler(v, PAGE), 0, token=TOKEN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    v.close()


def _get(port, path, cookie=None, **headers):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    con.putrequest("GET", path, skip_host="Host" in headers)
    if cookie:
        con.putheader("Cookie", cookie)
    for k, v in headers.items():
        con.putheader(k.replace("_", "-"), v)
    con.endheaders()
    r = con.getresponse()
    out = r.status, dict(r.getheaders()), r.read()
    con.close()
    return out


def _jar(port):
    _, headers, _ = _get(port, f"/?token={TOKEN}")
    return headers["Set-Cookie"].split(";", 1)[0]


# ------------------------------------------------------------------ the token


def test_without_the_token_nothing_is_served(server):
    """Anyone else on the login node reaches the same 127.0.0.1: without the
    token, or with a wrong one, every route is refused and says why."""
    from gmpas.viewer import _cookie_name

    for path in ("/", "/api/meta", FRAME, "/?token=wrong",
                 "/api/export/netcdf?var=areaCell&extent=0,10,0,5&nx=10&ny=10"):
        status, _, body = _get(server, path)
        assert status == 403 and b"access link" in body, path
    assert _get(server, "/api/meta", cookie=f"{_cookie_name(TOKEN)}=wrong")[0] == 403


def test_the_printed_address_trades_its_token_for_a_cookie(server):
    """The token leaves the address bar for an HttpOnly, SameSite=Strict
    cookie named for the token (two tunnelled servers may share a port), by
    a page that moves on by itself (a redirect from another site would not
    carry a Strict cookie), keeping the rest of the address."""
    from gmpas.viewer import _cookie_name

    status, headers, body = _get(server, f"/?token={TOKEN}")
    assert status == 200 and b'http-equiv="refresh" content="0;url=/"' in body
    assert TOKEN.encode() not in body
    cookie = headers["Set-Cookie"]
    assert cookie.startswith(f"{_cookie_name(TOKEN)}={TOKEN};")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert _cookie_name("a") != _cookie_name("b") and "8765" not in _cookie_name("a")

    status, _, body = _get(server, "/api/meta", cookie=cookie.split(";", 1)[0])
    assert status == 200 and b'"variables"' in body
    status, _, body = _get(server, f"/api/meta?a=1&token={TOKEN}&b=2")
    assert status == 200 and b"url=/api/meta?a=1&amp;b=2" in body


def test_another_apps_cookies_do_not_lock_the_owner_out(server):
    """The standard parser stops at the first cookie it cannot read; one set
    by any other local app hid gmpas's and locked its owner out."""
    jar = _jar(server)
    for other in ('prefs={"theme":"dark"}', "a b=c d", 'x="unclosed', "lone", "back=\\"):
        assert _get(server, "/api/meta", cookie=f"{other}; {jar}")[0] == 200, other


def test_gmpas_view_uses_a_token_unless_told_not_to(monkeypatch, tmp_path):
    """`gmpas view` serves with a fresh token and prints the address with it
    and a word to keep it private; `--no-token` serves open, as before."""
    from gmpas import cli, dashboard
    from gmpas.viewer import new_token, reach_lines

    seen = {}
    monkeypatch.setattr(dashboard, "serve", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(dashboard, "build", lambda *a, **k: ([], ""))
    path = write_mesh(tmp_path / "history.2012-01-01_00.00.00.nc",
                      [(0.0, 0.0), (10.0, 0.0)])
    cli.main(["view", str(path), "--cache-dir", str(tmp_path / "c")])
    assert seen["token"] is True
    cli.main(["view", str(path), "--cache-dir", str(tmp_path / "c"), "--no-token"])
    assert seen["token"] is False

    token = new_token()
    assert len(token) >= 24 and token != new_token()
    lines = reach_lines("127.0.0.1", 8765, token)
    assert f"http://127.0.0.1:8765/?token={token}" in "\n".join(lines)
    assert any("access token" in line for line in lines)
    assert "?token=" not in "\n".join(reach_lines("127.0.0.1", 8765))


# --------------------------------------------------------- other web sites


SITES = [
    # name, path, headers, status
    ("the page itself", "/", {}, 200),
    ("localhost by name", "/", {"Host": "localhost:{port}"}, 200),
    ("IPv6 loopback", "/", {"Host": "[::1]:{port}"}, 200),
    ("its own request", "/api/meta", {"Origin": "http://127.0.0.1:{port}",
                                      "Sec_Fetch_Site": "same-origin"}, 200),
    ("a link to the page", "/", {"Sec_Fetch_Site": "cross-site",
                                 "Sec_Fetch_Mode": "navigate"}, 200),
    ("DNS rebinding", "/api/meta", {"Host": "rebind.attacker.com:{port}"}, 403),
    ("another host", "/", {"Host": "evil.example"}, 403),
    ("another site", "/api/meta", {"Origin": "http://evil.example"}, 403),
    ("a sandboxed frame", "/api/meta", {"Origin": "null"}, 403),
    ("an <img> elsewhere", "/api/meta", {"Sec_Fetch_Site": "cross-site",
                                         "Sec_Fetch_Mode": "no-cors"}, 403),
    ("a link into an action", "/api/meta", {"Sec_Fetch_Site": "cross-site",
                                            "Sec_Fetch_Mode": "navigate"}, 403),
    ("a sibling subdomain", "/api/dims", {"Sec_Fetch_Site": "same-site"}, 403),
    ("another port here", "/api/meta", {"Origin": "http://127.0.0.1:1"}, 403),
]


@pytest.mark.parametrize("name, path, headers, status", SITES, ids=[s[0] for s in SITES])
def test_another_site_cannot_drive_the_viewer(server, name, path, headers, status):
    """A page elsewhere can point an <img> at an API route, or rename itself
    to 127.0.0.1 (DNS rebinding) and read the answers: both are refused even
    with the owner's cookie; the page and its own requests are not."""
    headers = {k: v.format(port=server) for k, v in headers.items()}
    got = _get(server, path, cookie=_jar(server), **headers)[0]
    assert got == status, f"{name}: {got}"


def test_every_answer_refuses_framing_sniffing_and_referrers(server):
    """No page elsewhere may frame the viewer (clickjacking), a browser may
    not guess a frame's type, and the address with its token never leaves in
    a Referer; frames are never cached."""
    jar = _jar(server)
    for path in ("/", "/api/meta", FRAME):
        status, headers, _ = _get(server, path, cookie=jar)
        assert status == 200, path
        assert headers["X-Content-Type-Options"] == "nosniff", path
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"], path
        assert headers["Referrer-Policy"] == "no-referrer", path
    assert _get(server, FRAME, cookie=jar)[1]["Cache-Control"] == "no-store"


# ------------------------------------------------------- what a request holds


def test_header_values_carry_no_line_breaks(server):
    """A download's name goes into Content-Disposition, and a file's own name
    can hold CR/LF: unfiltered, that writes headers of its own (#64). Control
    characters and quotes are stripped; an ordinary name is untouched."""
    from gmpas.viewer import _safe_header_value

    assert _safe_header_value("evil\r\nX-Injected: yes\r\n") == "evilX-Injected: yes"
    assert not set("\r\n\x00") & set(_safe_header_value("a\rb\nc\x00d"))
    assert _safe_header_value("ordinary_name.nc") == "ordinary_name.nc"

    status, headers, _ = _get(server, "/api/export/netcdf?var=areaCell&extent=0,10,0,5"
                                      "&nx=10&ny=10", cookie=_jar(server))
    assert status == 200
    assert "X-Injected" not in headers
    assert headers["Content-Disposition"].startswith('attachment; filename="areaCell_')


def test_an_expression_is_parsed_never_evaluated(server, tmp_path):
    """The derive box and the colour levels take text from the page; it goes
    through a fixed grammar, never Python's eval (#141), so code in it is
    refused in plain words and never runs."""
    from gmpas import derive
    from gmpas.palettes import parse_levels

    marker = tmp_path / "ran"
    code = f"__import__('os').system('touch {marker}')"
    with pytest.raises(KeyError, match="not a recognised derived expression"):
        derive.parse(code, {"areaCell"})
    with pytest.raises(ValueError, match="not understood"):
        parse_levels("__import__('os')")

    from urllib.parse import quote

    status, _, body = _get(server, f"/api/frame?var={quote(code)}&time=0&level=0"
                                   "&extent=0,10,0,5", cookie=_jar(server))
    assert status == 400 and b"Traceback" not in body
    assert not marker.exists()


def test_bad_requests_are_400_in_plain_words_and_paths_stay_inside(server, capsys):
    """A step past the end is a 400 that says so, not a traceback; a path
    that climbs out of the server serves nothing from disk; a client that
    leaves mid-answer is no traceback in the log."""
    from gmpas.viewer import _Server

    jar = _jar(server)
    status, _, body = _get(server, "/api/frame?var=areaCell&time=99999&level=0"
                                   "&extent=0,10,0,5", cookie=jar)
    assert status == 400 and b"outside" in body and b"IndexError" not in body
    for path in ("/../../../../etc/passwd", "/api/../../../etc/passwd",
                 "/%2e%2e/%2e%2e/etc/passwd"):
        status, _, body = _get(server, path, cookie=jar)
        assert b"root:" not in body, path

    srv = _Server.__new__(_Server)
    try:
        raise BrokenPipeError
    except BrokenPipeError:
        srv.handle_error(None, ("127.0.0.1", 1))
    assert capsys.readouterr().err == ""


def test_what_one_request_can_make_the_server_hold_is_bounded(server, monkeypatch):
    """Frame and overlay sizes come from the browser and are capped; big
    frames wait their turn; an animation too big to hold is refused; and a
    request that dribbles in a header at a time is cut off (slowloris)."""
    import socket
    import time
    import urllib.request

    from PIL import Image

    from gmpas import viewer

    assert viewer._px({"nx": "100000"}, "nx") == viewer.FRAME_MAX_PX
    assert viewer._px({"nx": "3"}, "nx") == 16 and viewer._px({}, "nx") is None
    assert viewer._frame_slot(8192, 8192) is viewer._big_frames
    assert viewer._frame_slot(1680, 980) is not viewer._big_frames
    with pytest.raises(ValueError, match="most is"):
        viewer._say_big_gif(2000, 8192, 8192)

    req = urllib.request.Request(
        f"http://127.0.0.1:{server}/api/overlay?extent=-10,20,-10,10&nx=1000000&ny=3",
        headers={"Cookie": _jar(server)})
    import io
    with urllib.request.urlopen(req, timeout=30) as r:
        assert Image.open(io.BytesIO(r.read())).size == (viewer.OVERLAY_MAX_PX, 16)

    monkeypatch.setattr(viewer.PageHandler, "request_deadline", 1.0)
    s = socket.create_connection(("127.0.0.1", server))
    s.sendall(b"GET /api/meta HTTP/1.1\r\n")
    t0, closed = time.monotonic(), False
    for _ in range(30):
        time.sleep(0.2)
        try:
            s.sendall(b"X-Slow: 1\r\n")
            if s.recv(1, socket.MSG_DONTWAIT) == b"":
                closed = True
                break
        except BlockingIOError:
            continue
        except OSError:
            closed = True
            break
    s.close()
    assert closed and time.monotonic() - t0 < 5


def test_a_slow_reader_still_gets_the_whole_answer(server, monkeypatch):
    """The request deadline and the socket timeout once bounded the whole
    answer: a big export down a slow tunnel stopped part way, with no error."""
    import socket
    import time

    from gmpas import viewer

    monkeypatch.setattr(viewer.PageHandler, "request_deadline", 0.5)
    monkeypatch.setattr(viewer.PageHandler, "timeout", 1.0)
    monkeypatch.setattr(viewer._PiecewiseWriter, "PIECE", 16384)
    jar = _jar(server)
    s = socket.create_connection(("127.0.0.1", server))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32768)
    s.sendall(f"GET /api/export/netcdf?var=areaCell&extent=0,10,0,5&nx=1200&ny=1200 "
              f"HTTP/1.0\r\nCookie: {jar}\r\n\r\n".encode())
    data, t0 = b"", time.monotonic()
    while chunk := s.recv(32768):
        data += chunk
        time.sleep(0.03)
    s.close()
    head, _, body = data.partition(b"\r\n\r\n")
    length = int(next(line.split(b":")[1] for line in head.split(b"\r\n")
                      if line.lower().startswith(b"content-length")))
    assert time.monotonic() - t0 > 1.5
    assert len(body) == length


# ------------------------------------------------------------ the mesh cache


def test_a_tampered_mesh_cache_is_built_again_not_trusted(tmp_path, monkeypatch):
    """The cache sits in a shared folder: an array swapped for a short one,
    arrays and meta.json shrunk to agree with each other, or the folder
    replaced by a symlink elsewhere are each built again (nothing written
    through the link); folders of builds killed outright are swept up, while
    one still being built is left alone."""
    import shutil
    import socket
    import subprocess
    import sys

    from gmpas.mesh import CACHED_ARRAYS, MpasMesh, cache_path

    monkeypatch.setenv("GMPAS_CACHE_DIR", str(tmp_path / "cache"))
    path = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
    MpasMesh.load(path)
    cache = cache_path(path)

    def plant(name, arr):
        # a new file put in place, as one planted would be
        np.save(tmp_path / "x.npy", arr)
        os.replace(tmp_path / "x.npy", cache / f"{name}.npy")

    plant("lon_cell", np.array(np.load(cache / "lon_cell.npy"))[:1])
    assert MpasMesh.load(path).lon_cell.shape == (3,), "a short array"

    meta = json.loads((cache / "meta.json").read_text())
    for name in CACHED_ARRAYS:
        plant(name, np.array(np.load(cache / f"{name}.npy"))[:1])
    (cache / "meta.json").write_text(json.dumps({**meta, "n_cells": 1, "n_edges": 1}))
    assert MpasMesh.load(path).lon_cell.shape == (3,), "a cache shrunk to agree"

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.rmtree(cache)
    cache.symlink_to(elsewhere, target_is_directory=True)
    assert MpasMesh.load(path).lon_cell.shape == (3,), "a symlinked cache"
    assert not cache.is_symlink() and list(elsewhere.iterdir()) == []

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    shutil.rmtree(cache)
    killed = cache.parent / (cache.name + ".partial-dead")
    killed.mkdir()
    (killed / "builder").write_text(f"{socket.gethostname()} {dead.pid}\n")
    running = cache.parent / (cache.name + ".partial-live")
    running.mkdir()
    (running / "builder").write_text(f"{socket.gethostname()} {os.getpid()}\n")
    MpasMesh.load(path)
    assert not killed.exists() and running.exists()
