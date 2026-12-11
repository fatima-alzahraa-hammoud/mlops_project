"""End-to-end test: a real browser uses the web page the way a person does.

    python -m pytest -m e2e                                        # starts the app itself
    E2E_BASE_URL=http://127.0.0.1:8000 python -m pytest -m e2e     # tests a running app
    E2E_HEADED=1 python -m pytest -m e2e                           # shows the browser, slowed down

Without E2E_BASE_URL, the app is started on a free port with the temporary test registry
(conftest.py). With it, the test drives that address: the CI container, or the live site.

The browser is Playwright's Chromium (`playwright install chromium`); when it is not
installed, the Edge or Chrome already on the machine is used. Every test also fails on any
JavaScript error on the page: the API smoke test never runs the page's code, this test does.
"""

import os
import re
import socket
import threading
import time
from pathlib import Path

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")
expect = playwright_api.expect

REPO_ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def base_url(request):
    """A running app: E2E_BASE_URL, or the app started here on the test registry."""
    if os.environ.get("E2E_BASE_URL"):
        yield os.environ["E2E_BASE_URL"].rstrip("/")
        return
    import uvicorn

    from app.main import create_app
    from app.model_service import ModelService

    shared_model = request.getfixturevalue("shared_model")
    old = os.environ.get("SAMPLES_DIR")
    os.environ["SAMPLES_DIR"] = str(REPO_ROOT / "samples")
    app = create_app(ModelService(shared_model, "champion"), load_in_background=False)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the app did not start")
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    if old is None:
        os.environ.pop("SAMPLES_DIR", None)
    else:
        os.environ["SAMPLES_DIR"] = old


HEADED = os.environ.get("E2E_HEADED", "") not in ("", "0")   # watch it: a visible window, slowed down


@pytest.fixture(scope="module")
def browser():
    show = {"headless": False, "slow_mo": 700} if HEADED else {}
    with playwright_api.sync_playwright() as p:
        errors = []
        for channel in (None, "msedge", "chrome"):       # Playwright's Chromium, else the local browser
            try:
                b = p.chromium.launch(channel=channel, **show) if channel else p.chromium.launch(**show)
                break
            except Exception as e:                       # noqa: BLE001 - try the next browser
                errors.append(f"{channel or 'chromium'}: {str(e).splitlines()[0]}")
        else:
            pytest.fail("no browser could start (run `playwright install chromium`): " + "; ".join(errors))
        yield b
        b.close()


@pytest.fixture
def page(browser, base_url):
    """A fresh page on the app; fails the test if the page throws a JavaScript error."""
    context = browser.new_context()
    pg = context.new_page()
    js_errors = []
    pg.on("pageerror", lambda e: js_errors.append(str(e)))
    pg.goto(base_url + "/")
    yield pg
    context.close()
    assert not js_errors, f"JavaScript errors on the page: {js_errors}"


def served_version(page, base_url) -> str:
    return str(page.request.get(base_url + "/model-info").json()["model_version"])


def test_page_shows_the_model_that_is_served(page, base_url):
    version = served_version(page, base_url)
    expect(page.locator("#status")).to_contain_text(f"version {version}", timeout=180_000)
    expect(page.locator("#dot")).to_have_class(re.compile(r"\bready\b"))
    expect(page).to_have_title("Tajweed rule detection")


def test_a_sample_page_shows_boxes_and_named_rules(page, base_url):
    version = served_version(page, base_url)
    expect(page.locator("#status")).to_contain_text("version", timeout=180_000)
    page.get_by_role("button", name="Sample 1").click()
    rows = page.locator("#results table tr")
    expect(rows.first).to_be_visible(timeout=60_000)
    if HEADED:
        page.wait_for_timeout(3000)                              # time to look at the boxes
    assert rows.count() >= 1
    expect(page.locator("#canvas")).to_be_visible()              # the page with its boxes
    expect(page.locator("#empty")).to_be_hidden()
    arabic = rows.first.locator(".ar").inner_text()
    assert re.search(r"[؀-ۿ]", arabic), f"no Arabic rule name in {arabic!r}"
    expect(page.locator("#meta")).to_contain_text(f"model version {version}")


def test_uploading_a_non_image_shows_the_error_message(page):
    expect(page.locator("#status")).to_contain_text("version", timeout=180_000)
    page.locator("#file").set_input_files(
        {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"this is not a picture"})
    error = page.locator("#results .error")
    expect(error).to_be_visible(timeout=30_000)
    expect(error).not_to_be_empty()
    if HEADED:
        page.wait_for_timeout(3000)                              # time to read the message
    expect(page.locator("#canvas")).to_be_hidden()               # nothing drawn
