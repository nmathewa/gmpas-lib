"""The page, in a real browser.

The pan is pointer-event code, and the way it broke could not be seen from
Python: a drag begun on the map became the browser's own image drag, which
fires `pointercancel` instead of `pointerup`, and the map then followed the
cursor with no button held. Only driving a browser catches that. Skipped when
Playwright is not installed, which is the ordinary test run.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("playwright", reason="browser tests need playwright")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A real viewer on a real port, serving the real page: two steps of a
    global field, so a step can change what is drawn."""
    from conftest import write_mesh
    from gmpas.viewer import PAGE, Viewer, _handler, bind

    folder = tmp_path_factory.mktemp("run")
    path = folder / "history.2012-01-01_00.00.00.nc"
    rng = np.random.default_rng(0)
    lon = rng.uniform(-180, 180, 600)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 600)))
    # cells wide enough to meet: a click anywhere on the map is on a cell
    areas = np.full(lon.size, 0.85 * 4 * np.pi * 6371229.0 ** 2 / lon.size)
    write_mesh(path, list(zip(lon, lat, strict=True)), areas=areas)
    with xr.open_dataset(path) as ds:
        full = ds.load()
    base = 280 + np.sin(np.radians(lat)) * 20
    full["theta"] = (("Time", "nCells"), np.stack([base, base + 5]))
    full.to_netcdf(path, mode="w")

    viewer = Viewer(folder, nx=600, ny=350)
    srv = bind(_handler(viewer, PAGE), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()
    viewer.close()


@pytest.fixture(scope="module")
def page(served):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:
            pytest.skip(f"no chromium: {exc}")
        pg = browser.new_page(viewport={"width": 1100, "height": 800})
        errors = []
        pg.on("pageerror", lambda exc: errors.append(str(exc)))
        pg.goto(served, wait_until="networkidle")
        pg.wait_for_function(
            "() => { const d = document.querySelector('#data');"
            "        return d && d.naturalWidth > 0; }", timeout=30000)
        pg.js_errors = errors
        yield pg
        browser.close()


def _zoom_in(pg, factor=4):
    """Pan is only possible zoomed in; at home the view is clamped to the mesh."""
    pg.evaluate(f"() => {{ view.w = home.w/{factor}; clamp(); schedule(0); }}")
    pg.wait_for_timeout(500)


def _drag(pg, dx, dy, steps=8):
    box = pg.locator("#wrap").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    pg.mouse.move(cx, cy)
    pg.mouse.down()
    for i in range(1, steps + 1):
        pg.mouse.move(cx + dx * i / steps, cy + dy * i / steps)
        pg.wait_for_timeout(12)
    pg.mouse.up()
    pg.wait_for_timeout(250)
    return box


def test_the_page_loads_with_no_script_errors(page):
    assert page.evaluate("() => M && M.variables.length > 0")
    assert page.js_errors == []


def test_a_global_box_is_never_framed_past_a_pole(page):
    """#65-#68: the pole-overshoot clamp was patched in the wrong place,
    reverted, and fixed at its source in fit(). In a window wider than 2:1 a
    global box must still not reach past +-90 degrees."""
    for width, height in ((1600, 500), (1100, 800), (700, 900)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(150)
        box = page.evaluate("() => { const v = fit([-180, 180, -90, 90]);"
                            " return boxOf(v); }")
        assert box[2] >= -90 - 1e-6 and box[3] <= 90 + 1e-6, f"{width}x{height}: {box}"
    page.set_viewport_size({"width": 1100, "height": 800})
    page.wait_for_timeout(150)


def test_dragging_moves_the_map_by_exactly_the_distance_dragged(page):
    """Not merely "it moved": the gesture and the map have to agree, and the
    browser never takes the drag for an image drag."""
    _zoom_in(page)
    page.evaluate("""() => {
        window.__seen = [];
        for (const t of ["dragstart", "pointercancel"])
            document.addEventListener(t, e => window.__seen.push(t), true);
    }""")
    before = page.evaluate("() => ({...view, box: boxOf(view)})")
    dx, dy = -150, 60
    box = _drag(page, dx, dy)
    after = page.evaluate("() => ({...view})")

    span = before["box"][1] - before["box"][0]
    tall = before["box"][3] - before["box"][2]
    assert after["clon"] == pytest.approx(before["clon"] - dx / box["width"] * span,
                                          abs=0.05 * abs(span))
    assert after["clat"] == pytest.approx(before["clat"] + dy / box["height"] * tall,
                                          abs=0.05 * abs(tall))
    assert page.evaluate("() => window.__seen") == []


def test_the_map_stops_following_the_cursor_when_let_go(page):
    """After a drag the map kept moving with the mouse, because only
    `pointerup` cleared the drag state; a right button never starts one."""
    _zoom_in(page)
    _drag(page, -120, 30)
    settled = page.evaluate("() => ({...view})")
    assert page.evaluate("() => drag === null")
    box = page.locator("#wrap").bounding_box()
    for i in range(1, 6):
        page.mouse.move(box["x"] + 40 + i * 40, box["y"] + 40 + i * 20)
        page.wait_for_timeout(15)
    page.wait_for_timeout(200)
    idle = page.evaluate("() => ({...view})")
    assert idle["clon"] == pytest.approx(settled["clon"], abs=1e-9)
    assert idle["clat"] == pytest.approx(settled["clat"], abs=1e-9)

    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(cx, cy)
    page.mouse.down(button="right")
    page.mouse.move(cx - 90, cy + 30)
    page.wait_for_timeout(40)
    assert page.evaluate("() => drag === null")
    page.mouse.up(button="right")


def test_a_click_reads_the_cell_under_it(page):
    """The probe shows the server's own cell for the clicked point."""
    page.click("#home")
    page.wait_for_timeout(400)
    box = page.locator("#wrap").bounding_box()
    with page.expect_response(lambda r: "api/probe" in r.url):
        page.mouse.click(box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.6)
    page.wait_for_timeout(200)
    pt = page.evaluate("() => probePt")
    want = page.evaluate(f"""async () => (await (await fetch(
        "api/probe?lon={pt['lon']}&lat={pt['lat']}&var=theta&time=0&level=0")).json()).cell""")
    assert f"cell {want}" in page.inner_text("#probe2")


def test_a_step_change_asks_for_that_step(page):
    page.locator("body").click(position={"x": 5, "y": 5})
    page.keyboard.press("Home")
    with page.expect_response(lambda r: "api/frame" in r.url and "time=1" in r.url) as resp:
        page.keyboard.press("ArrowRight")
    assert resp.value.ok
    assert int(page.eval_on_selector("#time", "e => e.value")) == 1
    assert page.inner_text("#tlab") == page.evaluate("() => M.labels[1]")
    page.keyboard.press("Home")


def test_the_colormap_picker_offers_common_first_and_redraws(page):
    """The palettes people use most come first, then the rest by family."""
    groups = page.eval_on_selector_all("#cmap optgroup", "g => g.map(x => x.label)")
    assert groups and "common" in groups[0].lower(), groups
    pick = page.eval_on_selector_all("#cmap option", "o => o.map(x => x.value)")[-1]
    with page.expect_response(
            lambda r: "api/frame" in r.url and f"cmap={pick}" in r.url) as resp:
        page.select_option("#cmap", pick)
    assert resp.value.ok


def test_a_colour_range_upside_down_or_not_a_number_is_said_not_drawn(page):
    page.evaluate("() => { lastRange = null; }")
    page.fill("#vmin", "310")
    page.fill("#vmax", "300")
    page.dispatch_event("#vmax", "change")
    page.wait_for_function(
        "() => /low to high/.test(document.querySelector('#msg').textContent)",
        timeout=5000)
    assert page.evaluate("() => document.querySelector('#vmin').classList.contains('bad')")
    page.fill("#vmax", "abc")
    page.dispatch_event("#vmax", "change")
    page.wait_for_function("() => /abc is not a number/.test("
                           "document.querySelector('#msg').textContent)", timeout=5000)
    page.fill("#vmin", "")
    page.fill("#vmax", "")
    page.dispatch_event("#vmax", "change")
    assert not page.evaluate(
        "() => document.querySelector('#vmin').classList.contains('bad')")


def test_the_theme_switch_turns_the_page_light_and_is_remembered(page):
    """A simple light/dark switch: the page's colours change with it, and a
    reload keeps the choice (stored in this browser only)."""
    bg = "() => getComputedStyle(document.body).backgroundColor"
    page.evaluate("() => { try{ localStorage.removeItem('gmpas-theme'); }catch(e){} "
                  "delete document.documentElement.dataset.theme; themeLabel(); }")
    start = page.evaluate("() => themeNow()")
    other = "light" if start == "dark" else "dark"
    before = page.evaluate(bg)
    page.click("#theme")
    assert page.evaluate("() => document.documentElement.dataset.theme") == other
    assert page.evaluate(bg) != before
    assert page.locator("#theme").inner_text() == start      # offers the way back
    page.reload(wait_until="networkidle")
    assert page.evaluate("() => document.documentElement.dataset.theme") == other
    page.click("#theme")                                     # leave it as found
    assert page.evaluate("() => themeNow()") == start
    assert page.js_errors == []


# theta / 0 warns in numpy, as it does for a user; the page is what is tested
@pytest.mark.filterwarnings("default::RuntimeWarning")
def test_a_bad_entry_is_said_and_never_sticks(page):
    """From a UI test of 2026-12-15: entries the page refused used to stay.
    Each case here is said in the status line and leaves the page working."""
    msg = "() => document.querySelector('#msg').textContent"
    ok = "() => document.querySelector('#data').src.startsWith('blob:')"

    def settle():
        page.wait_for_timeout(1200)

    page.evaluate("() => pick('theta')")
    settle()
    # a colour option the server refuses is not kept, here or after a reload
    gamma = page.locator("#colourForm .f", has_text="gamma").first.locator("input")
    gamma.fill("1e9")
    gamma.press("Enter")
    settle()
    assert "not kept" in page.evaluate(msg), page.evaluate(msg)
    assert "gamma" not in (page.evaluate("() => localStorage.getItem(colourKey())") or "")
    # a derived field that does not parse goes back to what was shown
    page.fill("#deriveExpr", "nosuch + 1")
    page.click("#deriveBtn")
    settle()
    assert page.evaluate("() => cur.name") == "theta", "the bad expression stayed"
    assert "not shown" in page.evaluate(msg), page.evaluate(msg)
    # a field with no finite value says so
    page.fill("#deriveExpr", "theta / 0")
    page.click("#deriveBtn")
    settle()
    assert "no value in view is finite" in page.evaluate(msg), page.evaluate(msg)
    page.evaluate("() => pick('theta')")
    settle()
    # a word in an extent box is named, not ignored
    page.fill("#elon0", "abc")
    page.click("#applyext")
    assert "abc is not a number" in page.evaluate(msg), page.evaluate(msg)
    page.fill("#elon0", "")
    # a colour range that runs backwards is neither drawn nor exported
    page.fill("#vmin", "300")
    page.fill("#vmax", "290")
    page.press("#vmax", "Enter")
    page.click("#expfig")
    settle()
    assert "not exported" in page.inner_text("#exphint"), page.inner_text("#exphint")
    page.click("#reset")
    settle()
    # the map's netCDF export is on offer
    assert not page.evaluate("() => document.querySelector('#expnc').disabled")
    assert page.evaluate(ok) and page.js_errors == []


def _fresh(page):
    page.evaluate("""() => { stopPlayback(); $("#clearanim").click();
        $("#vmin").value=""; $("#vmax").value=""; $("#time").value=0;
        view={...home}; pick("theta"); }""")
    page.wait_for_function("() => !drawCtrl && lastRange")


def _play(page):
    """Play what is selected until every frame is in, then pause."""
    page.evaluate("() => $('#anim').click()")
    page.wait_for_function(
        "() => { const e=[...anims.values()].pop(); return e && !e.loading; }")
    page.evaluate("() => stopPlayback()")


def _drawn(page):
    """The current #data image, as its pixels' data URL."""
    page.wait_for_function("() => $('#data').complete && $('#data').naturalWidth>0")
    return page.evaluate("""() => { const i=$("#data"), c=document.createElement("canvas");
        c.width=i.naturalWidth; c.height=i.naturalHeight;
        c.getContext("2d").drawImage(i,0,0); return c.toDataURL(); }""")


_SHOWN = "() => [boxOf(view), $('#ticks').innerHTML, $('#cblabel').textContent]"


def test_a_saved_animation_comes_back_with_its_own_bar_and_view(page):
    """Replayed from the list after moving on: the range, the bar, the box and
    the field are the animation's, derived fields too."""
    _fresh(page)
    page.evaluate("() => { $('#vmin').value='250'; $('#vmax').value='310';"
                  " pickDerived('theta - 1'); }")
    page.wait_for_function("() => !drawCtrl && lastRange && lastRange[0]===250")
    _play(page)
    was = page.evaluate(_SHOWN)
    page.evaluate("() => { $('#vmin').value=''; $('#vmax').value=''; pick('theta'); }")
    _zoom_in(page)
    page.wait_for_function("() => !drawCtrl && !redrawTimer")
    assert page.evaluate("() => $('#ticks').innerHTML") != was[1]
    page.evaluate("() => { togglePlay([...anims.keys()][0]); stopPlayback(); }")
    now = page.evaluate(_SHOWN)
    assert now[1:] == was[1:]
    assert now[0] == pytest.approx(was[0])
    assert page.evaluate("() => rendered") == pytest.approx(
        page.evaluate("() => outset(boxOf(view))"))
    assert page.evaluate("() => [cur.name, $('#vmin').value, $('#vmax').value]") == [
        "theta - 1", "250", "310"]
    # and its frames survive the draws between: played again, they still load
    page.evaluate("() => { $('#cmap').onchange(); }")
    page.wait_for_function("() => !drawCtrl")
    page.wait_for_timeout(200)
    page.evaluate("() => { togglePlay([...anims.keys()][0]); stopPlayback(); }")
    _drawn(page)
    assert page.js_errors == []


def test_one_typed_end_of_the_range_holds_through_an_animation(page):
    """With only a minimum typed, the maximum used to follow each frame, so
    one colour meant a different value at each step."""
    _fresh(page)
    page.evaluate("() => { $('#vmin').value='250'; draw(); }")
    page.wait_for_function("() => !drawCtrl && lastRange[0]===250")
    _play(page)
    ranges = page.evaluate("() => [...anims.values()].pop().heads.map(h => h[0])")
    assert len(ranges) == 2 and len(set(ranges)) == 1, ranges
    assert ranges[0].startswith("250.0,")
    _fresh(page)


def test_a_late_frame_does_not_replace_the_step_chosen(page):
    """A step already loaded is shown at once; the frame still being drawn for
    the step before used to land on top of it."""
    _fresh(page)
    _play(page)
    page.evaluate("() => { $('#time').value=1; $('#time').oninput({target:$('#time')}); }")
    want = _drawn(page)

    def late(route):
        page.wait_for_timeout(500)
        try:
            route.continue_()
        except Exception:           # given up by the page, as it should be
            pass

    page.route("**/api/frame?*", late)
    try:
        page.evaluate("() => { $('#time').value=0; draw();"
                      " $('#time').value=1; $('#time').oninput({target:$('#time')}); }")
        page.wait_for_timeout(1500)
    finally:
        page.unroute("**/api/frame?*")
    assert page.evaluate("() => +$('#time').value") == 1
    assert _drawn(page) == want
    assert page.js_errors == []
    _fresh(page)
