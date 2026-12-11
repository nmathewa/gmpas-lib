"""What keeps a gmpas server to its owner on a shared machine.

Every user of an HPC login node reaches 127.0.0.1, so `gmpas view` makes an
access token that every request must carry; the printed address has it, and
the first visit trades it for a cookie. The server also bounds what one
request can make it hold, and a mesh cache that has been tampered with -- a
symlink, an array of the wrong length -- is built again rather than trusted.
"""

from __future__ import annotations

import http.client
import threading

import numpy as np
import pytest

from conftest import write_mesh

TOKEN = "s3cret-token-for-tests"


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


def _get(port, path, cookie=None):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    con.request("GET", path, headers={"Cookie": cookie} if cookie else {})
    r = con.getresponse()
    out = r.status, dict(r.getheaders()), r.read()
    con.close()
    return out


def test_without_the_token_nothing_is_served(server):
    for path in ("/", "/api/meta", "/api/frame?var=areaCell&time=0&level=0&extent=0,10,0,5",
                 "/api/export/netcdf?var=areaCell&extent=0,10,0,5&nx=10&ny=10"):
        status, _, body = _get(server, path)
        assert status == 403, path
        assert b"access link" in body
    status, _, _ = _get(server, "/?token=wrong")
    assert status == 403


def test_the_printed_address_trades_its_token_for_a_cookie(server):
    status, headers, body = _get(server, f"/?token={TOKEN}")
    # a page that moves on by itself, not a 302: a redirect from a link on
    # another site would not carry the Strict cookie
    assert status == 200 and b'http-equiv="refresh" content="0;url=/"' in body
    assert TOKEN.encode() not in body
    from gmpas.viewer import _cookie_name

    cookie = headers["Set-Cookie"]
    assert cookie.startswith(f"{_cookie_name(TOKEN)}={TOKEN};")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    jar = cookie.split(";", 1)[0]
    status, _, body = _get(server, "/api/meta", cookie=jar)
    assert status == 200 and b'"variables"' in body
    status, _, _ = _get(server, "/api/meta", cookie=f"{_cookie_name(TOKEN)}=wrong")
    assert status == 403


def test_the_rest_of_the_address_survives_the_trade(server):
    status, _, body = _get(server, f"/api/meta?a=1&token={TOKEN}&b=2")
    assert status == 200 and b"url=/api/meta?a=1&amp;b=2" in body


def test_every_answer_refuses_framing_sniffing_and_referrers(server):
    status, headers, _ = _get(server, f"/?token={TOKEN}")
    jar = headers["Set-Cookie"].split(";", 1)[0]
    frame = "/api/frame?var=areaCell&time=0&level=0&extent=0,10,0,5"
    for path in ("/", "/api/meta", frame):
        status, headers, _ = _get(server, path, cookie=jar)
        assert status == 200, path
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert headers["Referrer-Policy"] == "no-referrer"
    _, headers, _ = _get(server, "/api/frame?var=areaCell&time=0&level=0&extent=0,10,0,5",
                         cookie=jar)
    assert headers["Cache-Control"] == "no-store"


def test_a_server_bound_without_a_token_is_open_as_before(tmp_path):
    from gmpas.viewer import PAGE, Viewer, _handler, bind

    write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0)])
    v = Viewer(tmp_path / "m.nc", nx=40, ny=30)
    srv = bind(_handler(v, PAGE), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert _get(srv.server_address[1], "/api/meta")[0] == 200
    finally:
        srv.shutdown()
        v.close()


def test_the_banner_prints_the_address_with_its_token():
    from gmpas.viewer import new_token, reach_lines

    token = new_token()
    assert len(token) >= 24 and token != new_token()
    text = "\n".join(reach_lines("127.0.0.1", 8765, token))
    assert f"http://127.0.0.1:8765/?token={token}" in text
    assert "?token=" not in "\n".join(reach_lines("127.0.0.1", 8765))


def test_gmpas_view_serves_with_a_token_unless_told_not_to(monkeypatch, tmp_path):
    from gmpas import cli, dashboard

    seen = {}
    monkeypatch.setattr(dashboard, "serve", lambda *a, **k: seen.update(k))
    # no viewer is built: one left reading in the background would share
    # HDF5 with whatever test runs next
    monkeypatch.setattr(dashboard, "build", lambda *a, **k: ([], ""))
    path = write_mesh(tmp_path / "history.2012-01-01_00.00.00.nc",
                      [(0.0, 0.0), (10.0, 0.0)])
    cli.main(["view", str(path), "--cache-dir", str(tmp_path / "c")])
    assert seen["token"] is True
    cli.main(["view", str(path), "--cache-dir", str(tmp_path / "c"), "--no-token"])
    assert seen["token"] is False


def test_an_animation_too_big_to_hold_is_refused():
    from gmpas import viewer

    with pytest.raises(ValueError, match="most is"):
        viewer._say_big_gif(2000, 8192, 8192)
    viewer._say_big_gif(10, 800, 600)                      # an ordinary one is fine


def test_big_frames_wait_their_turn():
    from gmpas import viewer

    assert viewer._frame_slot(8192, 8192) is viewer._big_frames
    assert viewer._frame_slot(1680, 980) is not viewer._big_frames


def test_a_mesh_cache_that_is_a_symlink_or_truncated_is_built_again(tmp_path):
    from gmpas.mesh import MpasMesh, cache_path

    path = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
    import os
    os.environ["GMPAS_CACHE_DIR"] = str(tmp_path / "cache")
    try:
        shape = MpasMesh.load(path).lon_cell.shape
        cache = cache_path(path)
        lon = np.array(np.load(cache / "lon_cell.npy"))
        # a new file put in place, as one planted would be: overwriting the
        # mapped file in place would fault the mapping itself
        np.save(tmp_path / "short.npy", lon[:1])
        os.replace(tmp_path / "short.npy", cache / "lon_cell.npy")
        again = MpasMesh.load(path)
        assert again.lon_cell.shape == shape

        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        import shutil
        shutil.rmtree(cache)
        cache.symlink_to(elsewhere, target_is_directory=True)
        third = MpasMesh.load(path)
        assert not cache.is_symlink() and third.lon_cell.shape == shape
        assert list(elsewhere.iterdir()) == []              # nothing written through it
    finally:
        del os.environ["GMPAS_CACHE_DIR"]


def _jar(port):
    _, headers, _ = _get(port, f"/?token={TOKEN}")
    return headers["Set-Cookie"].split(";", 1)[0]


def test_another_apps_cookies_do_not_lock_the_owner_out(server):
    """The standard parser stops at the first cookie it cannot read; one set
    by any other local app hid gmpas's and locked its owner out."""
    jar = _jar(server)
    for other in ('prefs={"theme":"dark"}', "a b=c d", 'x="unclosed', "lone", "back=\\"):
        status, _, _ = _get(server, "/api/meta", cookie=f"{other}; {jar}")
        assert status == 200, other


def test_the_cookie_is_named_for_the_token_not_the_port():
    """Two servers behind tunnels may share a port number: a cookie named by
    the port let the second overwrite the first's."""
    from gmpas.viewer import _cookie_name

    assert _cookie_name("a") != _cookie_name("b")
    assert _cookie_name("a") == _cookie_name("a")
    assert "8765" not in _cookie_name("a")


def test_a_request_from_another_port_of_this_machine_is_refused(server):
    jar = _jar(server)
    con = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    con.request("GET", "/api/meta", headers={"Cookie": jar,
                                              "Origin": "http://127.0.0.1:1"})
    assert con.getresponse().status == 403
    con.close()


def test_a_request_that_dribbles_in_is_cut_off(server, monkeypatch):
    import socket
    import time

    from gmpas import viewer

    monkeypatch.setattr(viewer.PageHandler, "request_deadline", 1.0)
    s = socket.create_connection(("127.0.0.1", server))
    s.sendall(b"GET /api/meta HTTP/1.1\r\n")
    t0 = time.monotonic()
    closed = False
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


def test_a_client_that_leaves_is_not_a_traceback(capsys):
    from gmpas.viewer import _Server

    srv = _Server.__new__(_Server)
    try:
        raise BrokenPipeError
    except BrokenPipeError:
        srv.handle_error(None, ("127.0.0.1", 1))
    assert capsys.readouterr().err == ""


def test_bad_requests_are_400_in_plain_words(server):
    jar = _jar(server)
    status, _, body = _get(server, "/api/frame?var=areaCell&time=99999&level=0"
                                   "&extent=0,10,0,5", cookie=jar)
    assert status == 400 and b"outside" in body and b"IndexError" not in body
    status, _, _ = _get(server, "/api/frame?var=areaCell&time=0&level=0"
                                "&extent=0,10,0,5&compress=99", cookie=jar)
    assert status == 200


def test_the_banner_says_to_keep_the_address_private():
    from gmpas.viewer import reach_lines

    assert any("access token" in line for line in reach_lines("127.0.0.1", 8765, "t"))


def test_a_shrunken_planted_cache_is_built_again(tmp_path, monkeypatch):
    """Arrays and meta.json cut to match one another still disagree with the
    mesh file's own header."""
    import json

    from gmpas.mesh import CACHED_ARRAYS, MpasMesh, cache_path

    monkeypatch.setenv("GMPAS_CACHE_DIR", str(tmp_path / "cache"))
    path = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
    MpasMesh.load(path)
    cache = cache_path(path)
    meta = json.loads((cache / "meta.json").read_text())
    for name in CACHED_ARRAYS:
        arr = np.array(np.load(cache / f"{name}.npy"))
        np.save(tmp_path / "x.npy", arr[:1])
        import os
        os.replace(tmp_path / "x.npy", cache / f"{name}.npy")
    meta.update(n_cells=1, n_edges=1)
    (cache / "meta.json").write_text(json.dumps(meta))
    assert MpasMesh.load(path).lon_cell.shape == (3,)


def test_a_slow_reader_gets_the_whole_answer(server, monkeypatch):
    """The request's deadline and the socket's timeout once bounded the whole
    answer: a big export down a slow tunnel stopped part way, with no error."""
    import socket
    import time

    from gmpas import viewer

    monkeypatch.setattr(viewer.PageHandler, "request_deadline", 0.5)
    monkeypatch.setattr(viewer.PageHandler, "timeout", 1.0)
    # pieces in proportion to the shortened timeout, as 1 MB is to 60 s
    monkeypatch.setattr(viewer._PiecewiseWriter, "PIECE", 16384)
    jar = _jar(server)
    s = socket.create_connection(("127.0.0.1", server))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32768)
    s.sendall(f"GET /api/export/netcdf?var=areaCell&extent=0,10,0,5&nx=1200&ny=1200 "
              f"HTTP/1.0\r\nCookie: {jar}\r\n\r\n".encode())
    data = b""
    t0 = time.monotonic()
    while chunk := s.recv(32768):
        data += chunk
        time.sleep(0.03)                        # well past both limits in all
    s.close()
    head, _, body = data.partition(b"\r\n\r\n")
    length = int(next(line.split(b":")[1] for line in head.split(b"\r\n")
                      if line.lower().startswith(b"content-length")))
    assert time.monotonic() - t0 > 1.5
    assert len(body) == length


def test_builds_killed_outright_are_swept_up(tmp_path, monkeypatch):
    """A SIGKILLed build cannot clean up after itself, and each attempt has a
    folder of its own: they piled up, a few GB each on a big mesh."""
    import os
    import socket
    import subprocess
    import sys

    from gmpas.mesh import MpasMesh, cache_path

    monkeypatch.setenv("GMPAS_CACHE_DIR", str(tmp_path / "cache"))
    path = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
    cache = cache_path(path)
    cache.parent.mkdir(parents=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    killed = cache.parent / (cache.name + ".partial-dead")
    killed.mkdir()
    (killed / "builder").write_text(f"{socket.gethostname()} {dead.pid}\n")
    running = cache.parent / (cache.name + ".partial-live")
    running.mkdir()
    (running / "builder").write_text(f"{socket.gethostname()} {os.getpid()}\n")

    MpasMesh.load(path)
    assert not killed.exists()                       # its builder is gone
    assert running.exists()                          # still being built
    assert not (cache / "builder").exists()
