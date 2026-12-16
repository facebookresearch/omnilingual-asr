"""Exercise the static guide in real browser engines with local test audio."""

import argparse
import re
import shutil
import wave
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import Browser, Page, Route, expect, sync_playwright

GUIDE = Path(__file__).resolve().parents[2] / "docs"
DEVICE_WIDTHS = {"chromium": 390, "firefox": 1280, "webkit": 390}


def open_guide(browser: Browser, base: str, engine: str) -> None:
    """Check the responsive guide, assigned prompts and downloadable practice WAV."""
    context = browser.new_context(
        viewport={"width": DEVICE_WIDTHS[engine], "height": 844},
        has_touch=engine != "firefox",
        is_mobile=engine != "firefox",
    )
    try:
        page = context.new_page()
        page.goto(base + "/?slot=pilot-s01#pilot")
        heading = page.get_by_role("heading", name="Record your Zomi voice")
        expect(heading).to_be_visible()
        page.get_by_role("button", name="Open pilot-s01-01 in recorder").click()
        expect(page.locator("#voice-prompt")).to_contain_text("Zingsang ciangin")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        page.get_by_role("tab", name="Train", exact=True).click()
        page.get_by_role("link", name="Play or save ten WAV practice samples").click()
        page.get_by_label("Choose a sample").select_option("pilot-s02-05")
        page.get_by_role("button", name="Load sample").click()
        expect(page.locator("#sample-status")).to_contain_text("pilot-s02-05 loaded")
        with page.expect_download() as saving:
            page.get_by_role("link", name="Save WAV sample").click()
        download = saving.value
        assert download.suggested_filename == "DEMO-pilot-s02-05.wav"
        with wave.open(str(download.path()), "rb") as audio:
            assert audio.getparams()[:4] == (1, 2, 16000, 80000)
    finally:
        context.close()


def capture_offline(page: Page, base: str) -> None:
    context = page.context
    origin = base.removesuffix("/zomi-speech")
    context.grant_permissions(["microphone"], origin=origin)
    receipts: list[str] = []

    def acknowledge(route: Route) -> None:
        payload = route.request.post_data_buffer or b""
        assert route.request.method == "POST"
        assert b"zomi-speech-evaluation-v1" in payload
        assert b"pilot-s01-01" in payload
        match = re.search(rb'name="id"\r\n\r\n([a-f0-9-]{36})\r\n', payload)
        assert match is not None
        receipt = match[1].decode("ascii")
        receipts.append(receipt)
        route.fulfill(status=201, json={"receipt": receipt})

    page.route("**/fixture-intake", acknowledge)
    page.goto(base + "/?slot=pilot-s01#pilot")
    page.wait_for_function("Boolean(navigator.serviceWorker.controller)")
    context.set_offline(True)
    page.reload()
    expect(page.locator("#voice-offline")).to_be_visible()
    page.get_by_role("button", name="Open pilot-s01-01 in recorder").click()
    page.locator("#record-voice").click()
    expect(page.locator("#voice-timer")).to_contain_text("0:01")
    page.locator("#stop-voice").click()
    expect(page.locator("#voice-playback")).to_be_visible()
    page.wait_for_function("document.querySelector('#voice-playback').readyState >= 1")
    send = page.locator("#send-voice")
    expect(send).to_be_disabled()
    page.locator("#voice-consent").check()
    expect(send).to_be_disabled()

    with page.expect_download() as saving:
        page.locator("#save-voice").click()
    download = saving.value
    assert download.suggested_filename.startswith("pilot-s01-01.")
    assert download.path().stat().st_size > 24

    context.set_offline(False)
    expect(page.locator("#voice-offline")).to_be_hidden()
    expect(send).to_be_enabled()
    send.click()
    expect(page.locator("#voice-receipt")).to_be_visible()
    assert len(receipts) == 1
    expect(page.locator("#voice-receipt-code")).to_have_value(receipts[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=DEVICE_WIDTHS)
    engine = parser.parse_args().engine
    with TemporaryDirectory() as temp:
        site = Path(temp) / "zomi-speech"
        shutil.copytree(GUIDE, site)
        index = site / "index.html"
        html = index.read_text(encoding="utf-8")
        html, count = re.subn(
            r'data-submission-url="[^"]+"',
            'data-submission-url="/fixture-intake"',
            html,
        )
        assert count == 1
        html = re.sub(r' data-submission-key="[^"]+"', "", html)
        index.write_text(html, encoding="utf-8")

        handler = partial(SimpleHTTPRequestHandler, directory=temp)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}/zomi-speech"
            try:
                with sync_playwright() as playwright:
                    args = []
                    if engine == "chromium":
                        args = [
                            "--use-fake-device-for-media-stream",
                            "--use-fake-ui-for-media-stream",
                        ]
                    browser = getattr(playwright, engine).launch(args=args)
                    open_guide(browser, base, engine)
                    if engine == "chromium":
                        capture_offline(browser.new_page(), base)
                    browser.close()
            finally:
                server.shutdown()
                thread.join()
    print(f"{engine}: browser checks passed.")


if __name__ == "__main__":
    main()
